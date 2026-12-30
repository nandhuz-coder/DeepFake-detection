import torch
from torch.utils.data import DataLoader, random_split

from AI_Model.models.deepfake_model import DeepfakeDetectionModel
from AI_Model.models.prototype_classifier import prototype_classification_loss
from AI_Model.training.dataset import DeepfakeDataset


def train_model(
    real_dir,
    fake_dir,
    epochs=10,
    batch_size=16,
    learning_rate=0.001,
    device=None
):

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    dataset = DeepfakeDataset(real_dir, fake_dir)

    if len(dataset) < 2:
        raise ValueError("At least two images are required.")

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    model = DeepfakeDetectionModel().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    for epoch in range(epochs):

        model.train()
        total_train_loss = 0.0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            scores = model(images)

            loss = prototype_classification_loss(
                scores,
                labels
            )

            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()

        average_train_loss = (
            total_train_loss / len(train_loader)
        )

        model.eval()
        total_val_loss = 0.0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                scores = model(images)

                loss = prototype_classification_loss(
                    scores,
                    labels
                )

                total_val_loss += loss.item()

        average_val_loss = (
            total_val_loss / len(val_loader)
        )

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {average_train_loss:.4f} "
            f"Validation Loss: {average_val_loss:.4f}"
        )

    return model