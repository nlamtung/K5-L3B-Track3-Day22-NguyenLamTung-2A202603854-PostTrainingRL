"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k must be ints")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Require 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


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
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, and families must be dicts")
    if not _is_int(iters) or iters < 1:
        raise ValueError("iters must be a positive int")
    if not _is_int(seed):
        raise ValueError("seed must be an int")

    keys = set(a.keys())
    if not keys or keys != set(b.keys()) or keys != set(families.keys()):
        raise ValueError("a, b, and families must have the same non-empty set of IDs")

    sorted_ids = sorted(keys)
    by_family: dict[str, list[float]] = defaultdict(list)
    deltas: list[float] = []

    for task_id in sorted_ids:
        if not _is_nonempty_str(task_id):
            raise ValueError("All IDs must be non-empty strings")
        va, vb, fam = a[task_id], b[task_id], families[task_id]
        if not (_is_real(va) and _is_real(vb)):
            raise ValueError("Values in a and b must be finite numbers")
        if not _is_nonempty_str(fam):
            raise ValueError("Family names must be non-empty strings")
        delta = float(va) - float(vb)
        deltas.append(delta)
        by_family[fam].append(delta)

    groups = [by_family[fam] for fam in sorted(by_family)]
    total_n = len(deltas)
    point = sum(deltas) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        acc = 0.0
        for grp in groups:
            m = len(grp)
            for _ in range(m):
                acc += grp[rng.randrange(m)]
        boot_means.append(acc / total_n)

    boot_means.sort()
    lo_idx = max(0, min(iters - 1, math.ceil(0.025 * iters) - 1))
    hi_idx = max(0, min(iters - 1, math.ceil(0.975 * iters) - 1))
    return float(point), float(boot_means[lo_idx]), float(boot_means[hi_idx])


def _compute_group_metrics(id_entries: list[tuple[list[dict], dict]], k_list: tuple[int, ...]) -> dict:
    all_rows: list[dict] = []
    greedy_correct = 0
    pass_sums = {k: 0.0 for k in k_list}

    for sampled, greedy_row in id_entries:
        n = len(sampled)
        c = sum(row["correct"] for row in sampled)
        for k in k_list:
            pass_sums[k] += pass_at_k(n, c, k)
        greedy_correct += greedy_row["correct"]
        all_rows.extend(sampled)
        all_rows.append(greedy_row)

    num_ids = len(id_entries)
    total_rows = len(all_rows)
    result = {f"pass_at_{k}": float(pass_sums[k] / num_ids) for k in k_list}
    result["greedy_accuracy"] = float(greedy_correct / num_ids)
    result["format_rate"] = float(sum(1 for r in all_rows if r["formatted"]) / total_rows)
    result["truncation_rate"] = float(sum(1 for r in all_rows if r["truncated"]) / total_rows)
    result["mean_length"] = float(sum(r["length"] for r in all_rows) / total_rows)
    return result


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
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not isinstance(k_list, (list, tuple)):
        raise ValueError("k_list must be a sequence of positive ints")
    ks: list[int] = []
    seen_k: set[int] = set()
    for k in k_list:
        if not _is_int(k) or k < 1 or k in seen_k:
            raise ValueError("k_list must contain unique positive ints")
        seen_k.add(k)
        ks.append(k)
    ks_tuple = tuple(ks)

    if not rows:
        return {}

    # Organize by checkpoint -> id -> (family, sampled, greedy, seen_sample_idx)
    grouped: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        family = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(family) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family, and id must be non-empty strings")
        if not _is_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, and truncated must be bool")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if not _is_int(length) or length < 0:
            raise ValueError("length must be a non-negative int")

        by_id = grouped[ckpt]
        if task_id not in by_id:
            by_id[task_id] = {
                "family": family,
                "sampled": [],
                "greedy": [],
                "sample_indices": set(),
            }
        entry = by_id[task_id]
        if entry["family"] != family:
            raise ValueError(f"Conflicting families for ({ckpt!r}, {task_id!r})")
        if sample_idx in entry["sample_indices"]:
            raise ValueError(f"Duplicate sample_idx {sample_idx} for ({ckpt!r}, {task_id!r})")
        entry["sample_indices"].add(sample_idx)
        if greedy:
            entry["greedy"].append(row)
        else:
            entry["sampled"].append(row)

    summary: dict[str, dict] = {}
    for ckpt in sorted(grouped):
        all_entries: list[tuple[list[dict], dict]] = []
        by_family_entries: dict[str, list[tuple[list[dict], dict]]] = defaultdict(list)

        for task_id, entry in grouped[ckpt].items():
            sampled = entry["sampled"]
            greedy_rows = entry["greedy"]
            if len(greedy_rows) != 1:
                raise ValueError(f"Expected exactly 1 greedy row for ({ckpt!r}, {task_id!r})")
            if not sampled:
                raise ValueError(f"Expected at least 1 sampled row for ({ckpt!r}, {task_id!r})")
            if any(k > len(sampled) for k in ks_tuple):
                raise ValueError(f"k in k_list exceeds number of sampled rows for ({ckpt!r}, {task_id!r})")
            pair = (sampled, greedy_rows[0])
            all_entries.append(pair)
            by_family_entries[entry["family"]].append(pair)

        ckpt_metrics = _compute_group_metrics(all_entries, ks_tuple)
        ckpt_metrics["by_family"] = {
            fam: _compute_group_metrics(by_family_entries[fam], ks_tuple)
            for fam in sorted(by_family_entries)
        }
        summary[ckpt] = ckpt_metrics

    return summary
