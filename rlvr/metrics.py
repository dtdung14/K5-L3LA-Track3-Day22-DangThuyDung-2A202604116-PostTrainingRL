"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not all(_is_int(v) for v in (n, c, k)):
        raise ValueError("n, c, k phải là int")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("cần 1 <= k <= n và 0 <= c <= n")
    if n - c < k:
        return 1.0
    # Xác suất rút k mẫu không hoàn lại mà mẫu nào cũng sai.
    return float(1 - math.comb(n - c, k) / math.comb(n, k))


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _nonempty_str(value) -> bool:
    return isinstance(value, str) and value != ""


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not all(isinstance(d, dict) for d in (a, b, families)):
        raise ValueError("a, b, families phải là dict")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("ba dict phải có cùng tập ID, ít nhất một ID")
    if not all(_nonempty_str(i) for i in ids):
        raise ValueError("ID phải là str khác rỗng")
    if not all(_is_finite(a[i]) and _is_finite(b[i]) for i in ids):
        raise ValueError("a và b phải chứa số hữu hạn")
    if not all(_nonempty_str(families[i]) for i in ids):
        raise ValueError("họ phải là str khác rỗng")
    if not _is_int(iters) or iters <= 0:
        raise ValueError("iters phải là int dương")
    if not _is_int(seed):
        raise ValueError("seed phải là int")

    # Gom delta theo họ; họ và ID đều sắp tăng để kết quả không phụ thuộc thứ tự dict.
    strata: dict[str, list[float]] = {}
    for i in sorted(ids):
        strata.setdefault(families[i], []).append(a[i] - b[i])
    ordered = [strata[f] for f in sorted(strata)]
    total = len(ids)
    point = sum(d for deltas in ordered for d in deltas) / total

    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        draw_sum = 0.0
        for deltas in ordered:
            m = len(deltas)
            for _ in range(m):
                draw_sum += deltas[rng.randrange(m)]  # rút cùng ID cho a và b (paired)
        means.append(draw_sum / total)
    means.sort()
    lo = means[math.ceil(0.025 * iters) - 1]
    hi = means[math.ceil(0.975 * iters) - 1]
    return point, lo, hi


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    try:
        ks = list(k_list)
    except TypeError as exc:
        raise ValueError("k_list phải là dãy int dương") from exc
    if not ks or not all(_is_int(k) and k > 0 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list phải là dãy int dương, không trùng")
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    if not rows:
        return {}

    # pairs[(checkpoint, id)] = {"family", "samples": [...], "greedy": [...], "idx": set()}
    pairs: dict[tuple[str, str], dict] = {}
    for row in rows:
        _check_row(row)
        key = (row["checkpoint"], row["id"])
        pair = pairs.setdefault(key, {"family": row["family"], "samples": [], "greedy": [], "idx": set()})
        if pair["family"] != row["family"]:
            raise ValueError(f"{key} có nhiều họ")
        if row["sample_idx"] in pair["idx"]:
            raise ValueError(f"trùng sample_idx ở {key}")
        pair["idx"].add(row["sample_idx"])
        pair["greedy" if row["greedy"] else "samples"].append(row)
    for key, pair in pairs.items():
        if not pair["samples"] or len(pair["greedy"]) != 1:
            raise ValueError(f"{key} cần ít nhất một mẫu thường và đúng một greedy")
        if max(ks) > len(pair["samples"]):
            raise ValueError(f"k lớn hơn số mẫu thường ở {key}")

    out: dict[str, dict] = {}
    for checkpoint in sorted({ckpt for ckpt, _ in pairs}):
        ckpt_pairs = [pair for (ckpt, _), pair in sorted(pairs.items()) if ckpt == checkpoint]
        summary = _summarize_pairs(ckpt_pairs, ks)
        summary["by_family"] = {
            family: _summarize_pairs([p for p in ckpt_pairs if p["family"] == family], ks)
            for family in sorted({p["family"] for p in ckpt_pairs})
        }
        out[checkpoint] = summary
    return out


def _check_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("mỗi dòng phải là dict")
    for key in ("checkpoint", "family", "id"):
        if not _nonempty_str(row.get(key)):
            raise ValueError(f"{key} phải là str khác rỗng")
    if not _is_int(row.get("sample_idx")) or row["sample_idx"] < 0:
        raise ValueError("sample_idx phải là int không âm")
    for key in ("greedy", "formatted", "truncated"):
        if not isinstance(row.get(key), bool):
            raise ValueError(f"{key} phải là bool")
    if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
        raise ValueError("correct phải là int 0 hoặc 1")
    if not _is_int(row.get("length")) or row["length"] < 0:
        raise ValueError("length phải là int không âm")


def _mean(values) -> float:
    values = list(values)
    return float(sum(values) / len(values))


def _summarize_pairs(pairs: list[dict], ks: list[int]) -> dict:
    """Các khóa số cho một nhóm cặp (checkpoint, id): pass@k trên mẫu thường, greedy riêng."""
    summary = {}
    for k in ks:
        summary[f"pass_at_{k}"] = _mean(
            pass_at_k(len(p["samples"]), sum(r["correct"] for r in p["samples"]), k) for p in pairs
        )
    summary["greedy_accuracy"] = _mean(p["greedy"][0]["correct"] for p in pairs)
    every_row = [r for p in pairs for r in p["samples"] + p["greedy"]]
    summary["format_rate"] = _mean(float(r["formatted"]) for r in every_row)
    summary["truncation_rate"] = _mean(float(r["truncated"]) for r in every_row)
    summary["mean_length"] = _mean(r["length"] for r in every_row)
    return summary
