"""In quota GPU Kaggle còn lại (giây) – dùng access token trong ~/.kaggle."""
import json
import sys

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiGetAcceleratorQuotaStatisticsRequest


def gpu_quota() -> dict:
    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as k:
        r = k.kernels.kernels_api_client.get_accelerator_quota_statistics(ApiGetAcceleratorQuotaStatisticsRequest())
    d = r.to_dict()
    g = d["gpuQuota"]

    def sec(s: str) -> float:
        s = str(s).rstrip("s")
        parts = s.split(".")
        return float(parts[0] + ("." + parts[1] if len(parts) > 1 else ""))

    used, total = sec(g.get("timeUsed", "0s")), sec(g.get("totalTimeAllowed", "0s"))
    return {"used_s": used, "total_s": total, "left_s": total - used, "refresh": d.get("quotaRefreshTime")}


if __name__ == "__main__":
    print(json.dumps(gpu_quota()))
