import torch
import os
import numpy as np
from datetime import datetime
from monai.networks.nets import resnet
from torch.utils.data import DataLoader

from Code.Datasets.WorkingMemoryDatasetTask import split_train_val, WorkingMemoryDataset
from torch.utils.tensorboard import SummaryWriter

# Creates a 3D ResNet50 model from MONAI
model = resnet.ResNet(
     block='bottleneck',  # 'bottleneck' for ResNet50/101/152
     layers = [3, 4, 6, 3], # ResNet50 layer configuration
     block_inplanes = [64, 128, 256, 512],
     spatial_dims=3,  # number of dimensions of input image -> 3D convolutions
     n_input_channels=1,  # single-channel input
     num_classes=2  # binary classification
)

# Optionally use pretrained 3D ResNet50
#model = resnet.resnet50(pretrained=True,
#                         n_input_channels=1,
#                         feed_forward=False,
#                         shortcut_type='B',
#                         bias_downsample=False)

#Experiment setup
PATH = '../../../lustre/mlnvme/data/etrunz_hpc-braindata/preprocessing/WM'
BATCHSIZE = 32
EPOCHS = 15

#unnormalized values
#MEAN_FACE = 0.01759876848665204
#STD_FACE = 4.47783612084768
#MEAN_TOOLS = 0.022112459959432045
#STD_TOOLS = 4.47783612084768
#MEAN_BODY = 0.030120068422611813
#STD_BODY = 4.478553484862543
#MEAN_PLACE = 0.018737770175203967
#STD_PLACE = 4.4977197091546035

#Normalized values
MEAN_FACE = 0.5278116347916253
STD_FACE = 0.18987470422844374
MEAN_TOOLS = 0.5325433303241545
STD_TOOLS = 0.18888355394861064
MEAN_BODY = 0.5233449325141144
STD_BODY = 0.19104786599309467
MEAN_PLACE = 0.5382591726589259
STD_PLACE = 0.18817421351927247

#dataset = WorkingMemoryDataset(path=PATH, mean=MEAN_TOOLS, std=STD_TOOLS, testtask='Tool')
#train_dataset, val_dataset = split_train_val(dataset)

# without augmentation
dataset = WorkingMemoryDataset(mode="train", path=PATH, mean=MEAN_BODY, std=STD_BODY, testtask='Body')
train_dataset, val_dataset = split_train_val(dataset)

train_loader = DataLoader(train_dataset, batch_size=BATCHSIZE, shuffle=True)
validation_loader = DataLoader(val_dataset, batch_size=BATCHSIZE, shuffle=True)

print('Training set has {} instances'.format(len(train_dataset)))
print('Validation set has {} instances'.format(len(val_dataset)))

#-------------------------------------------Training----------------------------------------------------------------------

# Optimizer / loss
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = torch.nn.CrossEntropyLoss()

# Device and parallelization
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = torch.nn.parallel.DataParallel(model)
model = model.to(device)
print(f"Using {device} device")

# Logging / checkpoints
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
log_dir = f"./runs/resnet50_3d_monai/{timestamp}"
writer = SummaryWriter(log_dir=log_dir)
checkpoint_dir = f"{log_dir}/checkpoints"
os.makedirs(checkpoint_dir, exist_ok=True)

print(f"{EPOCHS} epochs with each {len(train_loader)} batches")

counter = 1         # global step counter for train batches
v_counter = 1       # global step counter for val batches
best_val_loss=float("inf")

# Training loop
for epoch_number in range(EPOCHS):
    print(f"Epoche {epoch_number+1}/{EPOCHS}")
    list_train_loss = []
    list_train_accuracy = []
    list_val_loss = []
    list_val_accuracy = []

    #Train
    model.train()
    for idx, (data, labels) in enumerate(train_loader):
        print(f"Batch {idx + 1}/{len(train_loader)}")
        data = data.to(device)
        labels = labels.to(device)
        data_with_dim = data.unsqueeze(1)
        optimizer.zero_grad()
        predictions = model(data_with_dim.float())
        loss = loss_fn(predictions, labels)
        loss.backward()
        optimizer.step()
        predictions_max = torch.argmax(predictions, dim=1)
        accuracy = (predictions_max == labels).float().mean()

        print(f"    Loss: {loss.item()}")
        print(f"    Accuracy: {accuracy * 100}%")
        list_train_loss.append(loss.item())
        list_train_accuracy.append(accuracy.item())
        writer.add_scalar("Batch/Loss/train", loss.item(), counter)
        writer.add_scalar("Batch/Acc/train", accuracy.item(), counter)
        counter += 1

    print("Start validation")
    model.eval()
    with torch.no_grad():
        for v_idx, (v_data, v_labels) in enumerate(validation_loader):
            v_data = v_data.to(device)
            v_labels = v_labels.to(device)
            v_data_with_dim = v_data.unsqueeze(1)
            v_predictions = model(v_data_with_dim.float())
            v_loss = loss_fn(v_predictions, v_labels)
            v_predictions_max = torch.argmax(v_predictions, dim=1)
            v_accuracy = (v_predictions_max == v_labels).float().mean()

            print(f"    Validation Loss: {v_loss.item()}")
            print(f"    Validation Accuracy: {v_accuracy * 100}%")
            list_val_loss.append(v_loss.item())
            list_val_accuracy.append(v_accuracy.item())
            writer.add_scalar("Batch/Loss/val", v_loss.item(), v_counter)
            writer.add_scalar("Batch/Acc/val", v_accuracy.item(), v_counter)
            v_counter += 1

    # TensorBoard (per epoch)
    writer.add_scalar("Epoch/Loss/train", np.mean(list_train_loss), epoch_number + 1)
    writer.add_scalar("Epoch/Acc/train", np.mean(list_train_accuracy), epoch_number + 1)
    writer.add_scalar("Epoch/Loss/val", np.mean(list_val_loss), epoch_number + 1)
    writer.add_scalar("Epoch/Acc/val", np.mean(list_val_accuracy), epoch_number + 1)

    # Periodic checkpoints
    if (epoch_number + 1) % 5 == 0:
        checkpoint = {
            'epoch': epoch_number,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': np.mean(list_train_loss),
        }
        torch.save(checkpoint, f"{checkpoint_dir}/checkpoint_{timestamp}_epoch{epoch_number + 1}.pth")

    # Best model checkpoint (by val loss)
    if np.mean(list_val_loss) < best_val_loss:
        best_val_loss = np.mean(list_val_loss)
        checkpoint = {
            'epoch': epoch_number,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': np.mean(list_train_loss),
        }
        torch.save(checkpoint, f"{log_dir}/checkpoints/bestmodel_{timestamp}_epoch{epoch_number + 1}.pth")
