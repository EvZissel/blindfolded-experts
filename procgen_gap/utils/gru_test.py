import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import unittest
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader, SequentialSampler
from archs import PPOResNetBaseEncoder
from utils import init

class XORDataset(Dataset):
    def __init__(self, num_samples=1000, seq_length=1):
        # Generate random binary series
        self.series = torch.randint(0, 2, (num_samples, seq_length), dtype=torch.float32)

        # Create targets by XORing consecutive elements in each sequence
        self.targets = torch.zeros(num_samples, seq_length, dtype=torch.float32)
        self.masks = torch.zeros(num_samples, seq_length, dtype=torch.float32)


        for i in range(0, num_samples, 10):
            self.targets[i] = 0  # First element has no previous
            self.masks[i] = 0
            # XOR between consecutive elements starting from the third element
            for j in range(1, 10):
                self.targets[i + j] = float(self.series[j] != self.series[j - 1])
                self.masks[i + j] = 1
                # print(self.targets[i + j])

        # self.targets[num_samples/2] = 0  # Middle element has no previous
        # for j in range((num_samples / 2) + 1, num_samples):
        #     self.targets[j] = float(self.series[j] != self.series[j - 1])

    def __len__(self):
        return len(self.series)

    def __getitem__(self, idx):
        return self.series[idx], self.targets[idx], self.masks[idx]
    @staticmethod
    def get_dataloader(dataset, batch_size=100):
        """Creates a dataloader that preserves sequential ordering"""
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,  # Ensure sequential processing
            sampler=SequentialSampler(dataset)  # Force sequential sampling
        )


class XORGRU(nn.Module):
    def __init__(self, input_size=4, hidden_size=4):
        super().__init__()
        self.hidden_size = hidden_size
        init_relu_ = lambda m: init(m, nn.init.orthogonal_, lambda x: nn.init.constant_(x, 0),
                                    nn.init.calculate_gain("relu"))
        self.fc = init_relu_(nn.Linear(input_size, hidden_size))
        self.gru = nn.GRU(hidden_size, hidden_size)
        # self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x, hxs=None, mask=None):
        x = self.fc(x)
        # Initialize hidden state if not provided
        if hxs is None:
            hxs = torch.zeros(1, x.size(1), dtype=x.dtype)  # TODO check this

        # Process recurrent connection
        # we assume x.size(0) is the batch size
        if x.size(0) == hxs.size(0):  # test
            x, hxs = self.gru(x.unsqueeze(0), (hxs * mask).unsqueeze(0))
            x = x.squeeze(0)
            hxs = hxs.squeeze(0)
        else:  # train
            # hxs = hxs.detach()
            # Let's figure out which steps in the sequence have a zero for any agent
            # We will always assume t=0 has a zero in it as that makes the logic cleaner
            has_zeros = ((mask[1:] == 0.0) \
                         .any(dim=-1)
                         .nonzero()
                         .squeeze()
                         .cpu())

            # +1 to correct the masks[1:]
            if has_zeros.dim() == 0:
                # Deal with scalar
                has_zeros = [has_zeros.item() + 1]
            else:
                has_zeros = (has_zeros + 1).numpy().tolist()

            # Add t=0 and t=T to the list
            has_zeros = [0] + has_zeros + [x.size(0)]

            # hxs = hxs.unsqueeze(0)
            outputs = []
            for i in range(len(has_zeros) - 1):
                # We can now process steps that don't have any zeros in masks together!
                # This is much faster
                start_idx = has_zeros[i]
                end_idx = has_zeros[i + 1]

                rnn_scores, hxs =  self.gru(
                    x[start_idx:end_idx],
                    hxs * mask[start_idx].unsqueeze(0)) # .view(1, -1, 1)
                outputs.append(rnn_scores)
            # hxs = hxs.squeeze(0)

            x = torch.cat(outputs, dim=0)
        # out_last = x[-1]  # shape: (batch, hidden_size)
        # out_lin = self.fc(out_last)
        return torch.sigmoid(x), hxs

class TestXORGRULearning(unittest.TestCase):
    def test_xor_learning(self):

        # Create dataset and dataloader with sequential sampling
        dataset = XORDataset(num_samples=1000, seq_length=1)
        dataloader = XORDataset.get_dataloader(dataset, batch_size=100)
        # Now batches will contain consecutive samples in order
        model = PPOResNetBaseEncoder(observation_space=(1, ), hidden_size=10, action_space=1, use_actor_linear=False)
        # model = XORGRU(input_size=1, hidden_size=1)
        optimizer = optim.Adam(model.parameters(), lr=0.1)
        criterion = nn.BCELoss()
        losses = []
        mask = torch.tensor([1,1,1], dtype=torch.float32)
        # Example usage in training loop
        for epoch in range(500):
            for batch_idx, (data, target, mask) in enumerate(dataloader):
                # data shape: [100, 10]
                # target shape: [100, 10]
                outputs, _ = model(data, hxs=None, mask=mask)
                optimizer.zero_grad()
                loss = criterion(outputs, target)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
                # print("loss = ", loss.item(), "error = ", len(np.where(1*(outputs.detach().cpu().numpy().T > 0.5) == target.cpu().numpy().T)[0])) #), "output = ", outputs)
                print("loss = ", losses[-1], "error = ",
                      abs(outputs.detach().cpu().numpy() - target.cpu().numpy()).sum())
        # print("loss = ", losses[-1], "error = ", len(np.where(1*(outputs.detach().cpu().numpy().T > 0.5) == target.cpu().numpy().T)[0]))
        print("loss = ", losses[-1], "error = ", abs(outputs.detach().cpu().numpy() - target.cpu().numpy()).sum())


        # Verify that loss has decreased.
        # self.assertLess(losses[-1], losses[0], "Final loss did not drop below initial loss.")


if __name__ == '__main__':
    unittest.main()