import torch
import os
from monai.networks.nets import resnet
from torch.utils.data import DataLoader
from Code.Datasets.WorkingMemoryDatasetAUG import WorkingMemoryDataset
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import torch.nn.functional as F

print('start')
PATH_DATA = '../../../../lustre/mlnvme/data/etrunz_hpc-braindata/preprocessing'
PATH_MODEL_BASE = '../../../lustre/mlnvme/data/etrunz_hpc-braindata/preprocessing/runs/resnet50_3d_monai/20250311_205125/checkpoints'
SPLIT = 'participantSplit'

MEAN_RANDOM = 0.02351578246362963
STD_RANDOM = 4.49507697326796
MEAN_PARTICIPANT = 0.021764597423738742
STD_PARTICIPANT = 4.49813260903528

test_dataset = WorkingMemoryDataset(mode="test", path=PATH_DATA, split=SPLIT)
#test_dataset = WorkingMemoryDataset(mode="test", path=PATH_DATA, split=SPLIT, mean=MEAN_RANDOM, std=STD_RANDOM)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True)
print('Test set has {} instances'.format(len(test_dataset)))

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
