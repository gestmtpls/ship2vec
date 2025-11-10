import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F

from src.dataset import ShipMovementDataset
from src.model import ShipEncoder

def augment(x):
    noise = torch.randn_like(x) * 0.01
    return x + noise

def train(batch_size=64, epochs=5, lr=1e-4):
    dataset = ShipMovementDataset(seq_len=128)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = ShipEncoder(embed_dim=64)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        for batch in loader:
            view1 = augment(batch)
            view2 = augment(batch)

            emb1 = model(view1)
            emb2 = model(view2)

            emb1 = F.normalize(emb1, dim=1)
            emb2 = F.normalize(emb2, dim=1)

            loss = 1 - (emb1 * emb2).sum(dim=1).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1}/{epochs} - Loss: {loss.item():.4f}")

    torch.save(model.state_dict(), "ship2vec_encoder.pt")
    print(" Model saved to ship2vec_encoder.pt")

if __name__ == "__main__":
    train()
