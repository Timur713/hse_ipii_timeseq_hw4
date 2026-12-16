from copy import deepcopy

import torch
from torch import nn

QUANTILES = torch.tensor([0.1, 0.5, 0.9])


def pinball(actual, forecast):
    error = actual.unsqueeze(-1) - forecast
    return torch.maximum(QUANTILES * error, (QUANTILES - 1) * error)


class DemandMLP(nn.Module):
    def __init__(self, context, hidden, horizon):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(context, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 3 * horizon)
        )
        nn.init.constant_(self.net[-1].bias, 0.2)

    def forward(self, history):
        scale = 1 + history.mean(dim=1, keepdim=True)
        inputs = torch.log1p(history / scale)
        output = self.net(inputs).reshape(len(history), -1, 3)

        # Сеть предсказывает P10 и прибавки от P10 до P50 и от P50 до P90.
        quantiles = output.relu().cumsum(dim=2)
        return quantiles * scale.unsqueeze(-1)


def fit(data, validation, config):
    torch.manual_seed(config['seed'])
    context = config['context']
    horizon = config['horizon']
    model = DemandMLP(context, config['hidden'], horizon)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])

    # Сдвигаем окно на неделю, чтобы прогноз всегда начинался в один день недели.
    window = context + horizon
    train_end = validation.start
    start = (train_end - window) % 7
    windows = data[:, start:train_end].unfold(1, window, 7)
    train = windows.reshape(-1, window)
    val = torch.cat([data[:, day-context:day+horizon] for day in validation])

    scores = []
    best_score = float('inf')
    for _ in range(config['epochs']):
        order = torch.randperm(len(train))
        for batch in train[order].split(config['batch_size']):
            history, actual = batch[:, :context], batch[:, context:]
            loss = pinball(actual, model(history)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            forecast = model(val[:, :context])
            score = pinball(val[:, context:], forecast).mean().item()
        scores.append(score)
        if score < best_score:
            best_score = score
            best_model = deepcopy(model)

    return best_model, scores
