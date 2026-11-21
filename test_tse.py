"""Shape / invertibility smoke test for tse_model (no checkpoint, no data): python test_tse.py"""
import torch
import torch.nn as nn

from model.tse_model import EEGTSE, STFT, chunk, overlap_add


class StubTower(nn.Module):                                       # same output geometry as EEGTower: 64 Hz EEG, 5 s -> 150 Hz -> 248 frames
    def __init__(self, d=256):
        super().__init__()
        self.d = d
        self.p = nn.Parameter(torch.zeros(1))

    def forward(self, eeg, subject=None):
        return torch.randn(eeg.size(0), (int(eeg.size(1) * 150 / 64) - 8) // 3 + 1, self.d)


def main():
    torch.manual_seed(0)
    N = 80000
    st = STFT()
    x = torch.randn(2, N)
    X = st(x)
    assert X.shape == (2, 201, 501), X.shape
    print("STFT", tuple(X.shape), "| iSTFT reconstruction max err", float((st.inverse(X, N) - x).abs().max()))

    c, L = chunk(torch.randn(2, 8, 251), 16, 8)
    y = torch.randn(2, 8, 251)
    cc, L = chunk(y, 16, 8)
    print("chunk", tuple(cc.shape), "| overlap-add err", float((overlap_add(cc, 251, 16, 8, L) - y).abs().max()))

    m = EEGTSE(StubTower(), n_blocks=2)
    eeg = torch.randn(2, 320, 64)                                 # 5 s at 64 Hz
    out = m(x, eeg, torch.zeros(2, dtype=torch.long))
    assert out.shape == x.shape, out.shape
    # FiLM is zero-initialised: the EEG must not change the output at init
    o2 = m(x, torch.randn_like(eeg), torch.zeros(2, dtype=torch.long))
    print("out", tuple(out.shape), "| EEG-independent at init:", float((out - o2).abs().max()) < 1e-4)
    out.sum().backward()
    print("grad ok:", all(p.grad is not None for p in m.parameters() if p.requires_grad))


if __name__ == "__main__":
    main()
