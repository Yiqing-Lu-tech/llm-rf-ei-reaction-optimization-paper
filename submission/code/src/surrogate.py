"""代理模型层：baseline 用 Random Forest 集成回归。

对应策略文档第 3.4 节。选择 RF 而非直接上 GP 作为 baseline 的原因：
- 7~35 条训练数据下 GP 超参数（长度尺度、核权重）很容易学崩，RF 几乎不需要调参；
- 树间预测方差天然提供不确定性估计，配合 acquisition.py 的 EI / Thompson Sampling；
- 训练成本可忽略（毫秒级），40 轮里每轮都 retrain 也不会拖慢整体流程。

进阶版（BoTorch MixedSingleTaskGP）作为独立类添加在本文件末尾，默认不在
baseline 流程中启用，留给 P3 阶段接入。
"""
from __future__ import annotations

import numpy as np
import os

from sklearn.ensemble import RandomForestRegressor


class RandomForestSurrogate:
    def __init__(self, n_estimators: int = 300, random_state: int | None = None):
        # RF 并行度可用环境变量 RF_N_JOBS 控制。默认 -1（用满核，单种子调试最快）；
        # 多进程并行跑 20 种子时应设为小值（如 RF_N_JOBS=2），避免 8 进程 × 满核
        # 造成线程超额订阅反而变慢。
        n_jobs = int(os.environ.get("RF_N_JOBS", "-1"))
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=n_jobs,
            min_samples_leaf=1,
        )
        self._fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray,
            sample_weight: np.ndarray | None = None) -> "RandomForestSurrogate":
        self.model.fit(X, y, sample_weight=sample_weight)
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """返回 (均值, 标准差)，标准差来自树间预测的离散程度。"""
        if not self._fitted:
            raise RuntimeError("模型未训练，先调用 fit()")
        tree_preds = self._predict_trees(X)
        return tree_preds.mean(axis=0), tree_preds.std(axis=0)

    def _predict_trees(self, X: np.ndarray) -> np.ndarray:
        """返回形状 (n_trees, n_samples) 的逐树预测，供 Thompson Sampling 使用。"""
        return np.stack([tree.predict(X) for tree in self.model.estimators_])

    def sample_posterior(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Thompson Sampling：随机选一棵树的预测作为一次后验采样。"""
        tree_preds = self._predict_trees(X)
        chosen_tree = rng.integers(0, tree_preds.shape[0])
        return tree_preds[chosen_tree]


class GPSurrogate:
    """P3 进阶代理模型：BoTorch SingleTaskGP（Matérn-5/2 核），可跑在 GPU 上。

    与 RandomForestSurrogate 接口一致（fit / predict / sample_posterior），
    bo_loop.py 切换代理模型无需改动决策循环。

    设计说明：
    - 特征已是连续描述符 + Morgan 指纹位（features.py 产出），故用标准化后的
      Matérn-5/2 单尺度核（非 ARD，避免 1320 维超参在 <800 样本下过拟合）。
    - GPU：botorch/gpytorch 张量放到 CUDA（mars_env, torch cu121）。候选池大
      （Suzuki 5731）时 GP 后验推理在 GPU 上明显快于 CPU。
    - sample_weight（Buchwald 跨子集降权）映射为逐点观测噪声：权重越低→噪声越大
      →对后验影响越小，等价于软性降权。
    - 所有 botorch/gpytorch 依赖在方法内部惰性导入，故本文件在未装 botorch 的
      base 环境仍可正常 import（只是不能实例化 GPSurrogate）。
    """

    def __init__(self, random_state: int | None = None, device: str | None = None):
        import torch
        self.random_state = random_state
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._fitted = False
        self.model = None
        self._x_mean = self._x_std = None
        self._y_mean = self._y_std = None

    def fit(self, X: np.ndarray, y: np.ndarray,
            sample_weight: np.ndarray | None = None) -> "GPSurrogate":
        import torch
        from botorch.fit import fit_gpytorch_mll
        from botorch.models import SingleTaskGP
        from gpytorch.kernels import MaternKernel, ScaleKernel
        from gpytorch.mlls import ExactMarginalLogLikelihood

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)

        self._x_mean = X.mean(axis=0)
        self._x_std = X.std(axis=0)
        self._x_std[self._x_std < 1e-8] = 1.0
        self._y_mean = float(y.mean())
        self._y_std = float(y.std()) or 1.0

        Xs = (X - self._x_mean) / self._x_std
        ys = (y - self._y_mean) / self._y_std

        tkw = {"dtype": torch.double, "device": self.device}
        Xt = torch.tensor(Xs, **tkw)
        yt = torch.tensor(ys, **tkw)
        covar = ScaleKernel(MaternKernel(nu=2.5))

        if sample_weight is not None:
            w = np.asarray(sample_weight, dtype=np.float64).clip(min=1e-3)
            # 归一化到均值 1，再映射为逐点噪声：低权重 -> 大噪声 -> 影响小
            w = w / w.mean()
            yvar = (1.0 / w).reshape(-1, 1) * 1e-2
            Yvar = torch.tensor(yvar, **tkw)
            self.model = SingleTaskGP(Xt, yt, train_Yvar=Yvar, covar_module=covar)
        else:
            self.model = SingleTaskGP(Xt, yt, covar_module=covar)

        self.model = self.model.to(self.device)
        mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        fit_gpytorch_mll(mll)
        self.model.eval()
        self._fitted = True
        return self

    def _posterior_mean_std(self, X: np.ndarray):
        import torch
        Xs = (np.asarray(X, dtype=np.float64) - self._x_mean) / self._x_std
        Xt = torch.tensor(Xs, dtype=torch.double, device=self.device)
        with torch.no_grad():
            post = self.model.posterior(Xt)
            mean = post.mean.squeeze(-1).cpu().numpy()
            std = post.variance.clamp_min(1e-9).sqrt().squeeze(-1).cpu().numpy()
        return mean, std

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("模型未训练，先调用 fit()")
        mean, std = self._posterior_mean_std(X)
        # 反标准化回原始 Yield 量纲
        return mean * self._y_std + self._y_mean, std * self._y_std

    def sample_posterior(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Thompson Sampling：用逐点边际（mean + std·N(0,1)）近似采样，
        避免对大候选池（Suzuki 5731）构造满协方差矩阵导致的显存/算力开销。
        默认采集函数是 EI，本方法仅在 strategy=thompson 时用到。"""
        mean, std = self.predict(X)
        return mean + std * rng.standard_normal(size=mean.shape)


def _make_tanimoto_kernel(active_dims):
    """构造作用在指纹位上的 Tanimoto（Jaccard/MinMax）核。惰性定义以避免在未装
    gpytorch 的环境导入本模块时报错。

    对二进制向量 a,b： k(a,b) = <a,b> / (|a|² + |b|² - <a,b>)，是化学 GP 中编码
    结构相似性的标准 PSD 核（GAUCHE 等库同款）。它天然只看"共同置位的比例"，
    不受指纹维度/稀疏度影响，从而避免了标准化欧氏距离下指纹淹没描述符的问题。"""
    import torch
    from gpytorch.kernels import Kernel

    class TanimotoKernel(Kernel):
        is_stationary = False

        def forward(self, x1, x2, diag=False, last_dim_is_batch=False, **params):
            dot = x1 @ x2.transpose(-1, -2)
            s1 = (x1 * x1).sum(-1, keepdim=True)
            s2 = (x2 * x2).sum(-1, keepdim=True).transpose(-1, -2)
            k = dot / (s1 + s2 - dot).clamp_min(1e-9)
            if diag:
                return k.diagonal(dim1=-2, dim2=-1)
            return k

    return TanimotoKernel(active_dims=active_dims)


class CompositeGPSurrogate(GPSurrogate):
    """复合核 GP：Matérn(描述符) + Tanimoto(指纹) 的加性组合。

    动机：单尺度 Matérn 全特征 GP 会被 256 位指纹主导欧氏距离（实测 Buchwald
    best=75.7）；纯描述符 GP 又丢失结构信息（Suzuki 反不敌 RF）。复合核让：
      - 7 个物化描述符（标准化）走 Matérn-5/2 核 —— 捕捉电子/位阻/极性的连续效应；
      - 256 位指纹（**保留原始 0/1**）走 Tanimoto 核 —— 显式编码结构相似性；
    两个 ScaleKernel 相加，各自独立学习信号方差，互不干扰量纲。

    关键实现：只标准化描述符列，指纹列原样保留（Tanimoto 需二进制），因此重写
    fit 的特征预处理；predict 复用父类逻辑但走本类的标准化。"""

    def __init__(self, random_state=None, device=None,
                 desc_idx=None, fp_idx=None):
        super().__init__(random_state=random_state, device=device)
        # 描述符/指纹在“完整特征向量”中的列下标（由 bo_loop 依变量数传入）
        self.desc_idx = desc_idx
        self.fp_idx = fp_idx

    def fit(self, X, y, sample_weight=None):
        import torch
        from botorch.fit import fit_gpytorch_mll
        from botorch.models import SingleTaskGP
        from gpytorch.kernels import MaternKernel, ScaleKernel
        from gpytorch.mlls import ExactMarginalLogLikelihood

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        n_desc = len(self.desc_idx)

        # 仅对描述符列做标准化；指纹列保持原始 0/1
        Xd = X[:, self.desc_idx]
        Xf = X[:, self.fp_idx]
        self._x_mean = Xd.mean(axis=0)
        self._x_std = Xd.std(axis=0)
        self._x_std[self._x_std < 1e-8] = 1.0
        self._y_mean = float(y.mean())
        self._y_std = float(y.std()) or 1.0

        Xd_s = (Xd - self._x_mean) / self._x_std
        # 拼回“前段=标准化描述符，后段=原始指纹”的统一矩阵，交给复合核按 active_dims 取列
        X_combined = np.concatenate([Xd_s, Xf], axis=1)
        ys = (y - self._y_mean) / self._y_std

        tkw = {"dtype": torch.double, "device": self.device}
        Xt = torch.tensor(X_combined, **tkw)
        yt = torch.tensor(ys, **tkw)

        desc_dims = list(range(n_desc))
        fp_dims = list(range(n_desc, n_desc + len(self.fp_idx)))
        covar = (ScaleKernel(MaternKernel(nu=2.5, active_dims=desc_dims))
                 + ScaleKernel(_make_tanimoto_kernel(fp_dims)))

        if sample_weight is not None:
            w = np.asarray(sample_weight, dtype=np.float64).clip(min=1e-3)
            w = w / w.mean()
            Yvar = torch.tensor((1.0 / w).reshape(-1, 1) * 1e-2, **tkw)
            self.model = SingleTaskGP(Xt, yt, train_Yvar=Yvar, covar_module=covar)
        else:
            self.model = SingleTaskGP(Xt, yt, covar_module=covar)

        self.model = self.model.to(self.device)
        mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        fit_gpytorch_mll(mll)
        self.model.eval()
        self._fitted = True
        return self

    def _posterior_mean_std(self, X):
        import torch
        X = np.asarray(X, dtype=np.float64)
        Xd_s = (X[:, self.desc_idx] - self._x_mean) / self._x_std
        X_combined = np.concatenate([Xd_s, X[:, self.fp_idx]], axis=1)
        Xt = torch.tensor(X_combined, dtype=torch.double, device=self.device)
        with torch.no_grad():
            post = self.model.posterior(Xt)
            mean = post.mean.squeeze(-1).cpu().numpy()
            std = post.variance.clamp_min(1e-9).sqrt().squeeze(-1).cpu().numpy()
        return mean, std


# 向后兼容：旧名 MixedGPSurrogate 指向 GPSurrogate
MixedGPSurrogate = GPSurrogate
