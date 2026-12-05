"""EEG 예측 모델: Temporal Encoder → [공간 섞기 자리] → GRU → 출력층.

텐서 모양 (B=배치, T=과거 길이, N=노드 수(채널 또는 뇌 영역), F=특징, H=미래 길이)

  x            (B, T, N)
  Encoder      (B, T', N, F)   노드마다 같은 1D conv를 따로 적용. 노드끼리 안 섞임
  Spatial      (B, T', N, F)   시점마다 노드끼리 섞기   ← none / learned / gcn
  GRU          (B, N, G)       노드마다 같은 GRU를 따로 적용. 시간 흐름 요약
  Head         (B, H, N)       노드마다 미래 H칸

실습 노트북과 다른 점: 노트북의 Encoder는 영역들을 한꺼번에 섞었지만, 여기서는
노드 축을 끝까지 유지해요. 그래야 팀원의 GCN이 "노드 = 뇌 영역" 그래프 위에서 일할 수 있어요.
"""
import torch
import torch.nn as nn


class TemporalEncoder(nn.Module):
    """노드별 1D conv: 신호 한 줄 (T,) → 특징 (T', F). 모든 노드가 같은 가중치 공유."""

    def __init__(self, feat, layers, stride, kernel, dropout):
        super().__init__()
        mods, c_in = [], 1
        for _ in range(layers):
            mods += [nn.Conv1d(c_in, feat, kernel, stride=stride, padding=kernel // 2),
                     nn.GELU(), nn.Dropout(dropout)]
            c_in = feat
        self.net = nn.Sequential(*mods)

    def forward(self, x):                        # (B, T, N)
        B, T, N = x.shape
        z = x.permute(0, 2, 1).reshape(B * N, 1, T)
        z = self.net(z)                          # (B*N, F, T')
        F_, T2 = z.shape[1], z.shape[2]
        return z.reshape(B, N, F_, T2).permute(0, 3, 1, 2)   # (B, T', N, F)


class NoSpatial(nn.Module):
    """노드끼리 아무것도 안 섞음 → 각 노드는 자기 과거만 보고 예측."""

    def forward(self, z, adj=None):
        return z


class LearnedSpatial(nn.Module):
    """데이터에서 N×N 섞는 비율을 직접 학습 (구조 정보 없이 '아무 연결이나' 허용).

    H1 비교에서 중요한 대조군: A_p 모델이 이것보다 좋아야
    "공간 섞기 자체"가 아니라 "구조적 연결 정보"가 도움 된다고 말할 수 있음.
    """

    def __init__(self, n_nodes, feat):
        super().__init__()
        self.W = nn.Parameter(torch.zeros(n_nodes, n_nodes))   # 0에서 시작 = 처음엔 NoSpatial과 같음
        self.proj = nn.Linear(feat, feat)

    def forward(self, z, adj=None):
        return z + torch.einsum("nm,btmf->btnf", self.W, self.proj(z))


class GraphConv(nn.Module):
    """GCN 한 층 (참고 구현, 팀원이 바꿔 쓰면 됨): z + σ(Â z Θ).

    adj: (N, N) 또는 (B, N, N). 사람마다 A_p가 다르니 배치 차원 허용.
    노드 순서가 x의 노드 순서와 반드시 같아야 함.
    """

    def __init__(self, feat):
        super().__init__()
        self.theta = nn.Linear(feat, feat)
        self.act = nn.GELU()

    @staticmethod
    def normalize(adj):
        adj = adj + torch.eye(adj.shape[-1], device=adj.device)       # 자기 자신 연결
        d = adj.sum(-1).clamp(min=1e-6).rsqrt()
        return d.unsqueeze(-1) * adj * d.unsqueeze(-2)                # D^-1/2 A D^-1/2

    def forward(self, z, adj):
        a = self.normalize(adj)
        if a.dim() == 2:
            h = torch.einsum("nm,btmf->btnf", a, z)
        else:
            h = torch.einsum("bnm,btmf->btnf", a, z)
        return z + self.act(self.theta(h))


class EEGForecaster(nn.Module):
    def __init__(self, n_nodes, horizon, feat=32, conv_layers=2, conv_stride=2, kernel=7,
                 gru_hidden=64, spatial="none", dropout=0.1, residual=True):
        super().__init__()
        self.residual = residual
        self.encoder = TemporalEncoder(feat, conv_layers, conv_stride, kernel, dropout)
        self.spatial_type = spatial
        self.spatial = {"none": lambda: NoSpatial(),
                        "learned": lambda: LearnedSpatial(n_nodes, feat),
                        "gcn": lambda: GraphConv(feat)}[spatial]()
        self.gru = nn.GRU(feat, gru_hidden, batch_first=True)
        self.head = nn.Linear(gru_hidden, horizon)

    def forward(self, x, adj=None):              # x: (B, T, N)
        B, T, N = x.shape
        z = self.encoder(x)                      # (B, T', N, F)
        z = self.spatial(z, adj)                 # (B, T', N, F)
        T2, F_ = z.shape[1], z.shape[3]
        z = z.permute(0, 2, 1, 3).reshape(B * N, T2, F_)
        _, h = self.gru(z)                       # h: (1, B*N, G)
        out = self.head(h[0]).reshape(B, N, -1).permute(0, 2, 1)   # (B, H, N)
        if self.residual:                        # "지금 값에서 얼마나 변할지"를 예측
            out = out + x[:, -1:, :]
        return out


def build_model(cfg, n_nodes, horizon):
    m = cfg["model"]
    return EEGForecaster(n_nodes, horizon, feat=m["feat"], conv_layers=m["conv_layers"],
                         conv_stride=m["conv_stride"], kernel=m["kernel"],
                         gru_hidden=m["gru_hidden"], spatial=m["spatial"],
                         dropout=m["dropout"], residual=m.get("residual", True))
