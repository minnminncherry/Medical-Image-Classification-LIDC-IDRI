from sklearn.model_selection import train_test_split
from torchvision import transforms, models
import torch
import torch.nn as nn

class first_data_model():
    def __init__(self, dataset):
        self.dataset = dataset
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Convert dataset to a list of (image, label) tuples
    def preprocess_data(self, dataset):
        processed_data = [(img, patient_id, self_label) for img, patient_id, self_label in dataset]
        return processed_data

    # split dataset into two training and testing
    def define_dataset(self, dataset, split_ratio=0.8):
        X_train, X_test = train_test_split(dataset, train_size=split_ratio, random_state=42)
        print(f"Dataset split into {len(X_train)} training samples and {len(X_test)} testing samples.")
        return X_train, X_test

    # delete samples with specific labels from the dataset
    def delete_dataset(self, dataset, labels_to_delete):
        filtered_data = [row for row in dataset if row[2] not in labels_to_delete]
        print(f"Deleted samples with labels {labels_to_delete}. Remaining samples: {len(filtered_data)}")
        return filtered_data

    # define the resnet model
    def define_resnet_model(self):
        model = models.resnet50(pretrained=True)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, 5) 
        return model
    
    def model_training(self,train_loader, model, loss, optimizer, epochs):
        model.to(self.device)
        total_loss = 0
        correct = 0
        total = 0
        for epoch in range(epochs):
            model.train()
            for batch_idx, (data, pids, target) in enumerate(train_loader):
                # Average images per patient
                data = data.mean(dim=1)  # [batch_size, C, H, W]
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                output = model(data)
                loss_value = loss(output, target)
                loss_value.backward()
                optimizer.step()

                total_loss += loss_value.item()
                _, predicted = torch.max(output, 1)
                correct += (predicted == target).sum().item()
                total += target.size(0)
            
            train_acc = (correct / total) if total > 0 else 0
            print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}, Train Accuracy: {train_acc:.4f}")
        return model

    def model_eval(self, test_loader, model, loss, optimizer, epochs, lr):
        model.to(self.device)
        for epoch in range(epochs):
            model.eval()
            total_loss = 0
            correct = 0
            total = 0
            with torch.no_grad():
                for batch_idx, (data, pids, target) in enumerate(test_loader):
                    # Average images per patient
                    data = data.mean(dim=1)  # [batch_size, C, H, W]
                    data, target = data.to(self.device), target.to(self.device)
                    output = model(data)
                    loss_value = loss(output, target)
                    total_loss += loss_value.item()
                    _, predicted = torch.max(output, 1)
                    correct += (predicted == target).sum().item()
                    total += target.size(0)
            
            test_acc = (correct / total) if total > 0 else 0
            print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(test_loader):.4f}, Test Accuracy: {test_acc:.4f}")