"""Window-statistic feature extraction and XGBoost regressor factory."""
import numpy as np

def sequence_features(sequences: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Summarize (N,T,F) sequences without mixing examples or using targets."""
    x=np.asarray(sequences,dtype=np.float32)
    if x.ndim!=3 or not np.isfinite(x).all(): raise ValueError("sequences must be a finite (N,T,F) array")
    n,t,f=x.shape
    if t<2: raise ValueError("at least two time steps are required for trends")
    latest=x[:,-1,:]; mean=x.mean(axis=1); std=x.std(axis=1); minimum=x.min(axis=1); maximum=x.max(axis=1)
    centered=np.arange(t,dtype=np.float32)-(t-1)/2
    slope=np.einsum('t,ntf->nf',centered,x)/(centered@centered)
    blocks=[latest,mean,std,minimum,maximum,slope]
    names=[f"{kind}_{i}" for kind in ("latest","mean","std","min","max","slope") for i in range(f)]
    return np.concatenate(blocks,axis=1),names

def make_regressor(**overrides):
    try: from xgboost import XGBRegressor
    except ImportError as exc: raise ImportError("XGBoost is required; install with pip install xgboost") from exc
    params=dict(n_estimators=500,max_depth=5,learning_rate=.04,subsample=.8,colsample_bytree=.8,
                objective="reg:squarederror",eval_metric="rmse",n_jobs=4,random_state=42,
                tree_method="hist")
    params.update(overrides)
    return XGBRegressor(**params)
