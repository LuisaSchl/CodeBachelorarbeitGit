import torch
import os
from monai.networks.nets import resnet
from torch.utils.data import DataLoader
from Code.Datasets.WorkingMemoryDatasetTask import WorkingMemoryDataset
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import torch.nn.functional as F

PATH_DATA = '../../../lustre/mlnvme/data/etrunz_hpc-braindata/preprocessing/WM'
#PATH_MODEL_BASE = '../../../lustre/mlnvme/data/etrunz_hpc-braindata/preprocessing/runs/resnet50_3d_monai/20250624_115618/checkpoints'
PATH_MODEL_BASE = 'runs/resnet50_3d_monai/20250624_230144/checkpoints'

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


test_dataset = WorkingMemoryDataset(mode="test", path=PATH_DATA, mean=MEAN_BODY, std=STD_BODY, testtask='BODY')
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True)
print('Test set has {} instances'.format(len(test_dataset)))

print(test_dataset.testtask)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

model = torch.nn.DataParallel(model)

model_files = [f for f in os.listdir(PATH_MODEL_BASE) if f.endswith('.pth')]

# test loop
for model_file in sorted(model_files):
    model_path = os.path.join(PATH_MODEL_BASE, model_file)
    print(f'\nLoading model: {model_file}')

    print('before checkpoint')
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    model.load_state_dict(checkpoint['model_state_dict'])

    model = model.to(device)

    print(f"Model is running on: {device}")

    print('after loading model')

    model.eval()

    all_labels = []
    all_predictions = []
    with torch.no_grad():
        for idx, (data, label) in enumerate(test_loader):
            data = data.to(device)
            label = label.to(device)
            data_with_dim = data.unsqueeze(1)
            outputs = model(data_with_dim.float())
            probabilities = F.softmax(outputs, dim=1)
            predictions = torch.argmax(probabilities, dim=1)

            all_labels.extend(label.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

        # Evaluation
        accuracy = accuracy_score(all_labels, all_predictions)
        conf_matrix = confusion_matrix(all_labels, all_predictions)
        class_report = classification_report(all_labels, all_predictions)

        print(f'Accuracy: {accuracy:.4f}')
        print('Confusion Matrix:\n', conf_matrix)
        print('Classification Report:\n', class_report)
