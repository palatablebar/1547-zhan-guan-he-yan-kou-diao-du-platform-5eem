from ..arrival_exposure.service import transform
from ..entry_rotations.contracts import FIELDS, MeasureIssue
from ..entry_rotations.service import read_assay
from ..ticket_windows.contracts import WindowRule
from ..visitor_counts.service import predict_one
from .contracts import ReviewRow, ReviewSheet
from .service import check_point

MEASURE_KEYS = tuple(FIELDS)


def _sequence(record):
    measures = tuple(-1. if getattr(record, key) is None else getattr(record, key) for key in MEASURE_KEYS)
    return (record.revision, record.received,
            record.result_day if record.result_day is not None else -1,
            record.cohort, record.day, *measures,
            record.outcome if record.outcome is not None else -1.)


def decode_versions(documents, as_of):
    """按单号归组复核日前到站的全部有效版次，组内次序与单据到达顺序无关。"""
    if type(as_of) is not int or as_of not in range(3651):
        raise ValueError('复核日应为 0–3650 之间的整数')
    grouped = {}
    for row in documents:
        try:
            record = read_assay(row)
        except MeasureIssue:
            continue
        if record.received <= as_of:
            grouped.setdefault(record.key, []).append(record)
    return {key: tuple(sorted(group, key=_sequence)) for key, group in grouped.items()}


def opening_version(versions):
    """开场日已收到的最高版次；同版读数冲突时开场状态无法认定。"""
    candidates = [record for record in versions if record.received <= record.day]
    if not candidates:
        return None, 'NO_OPENING_VERSION'
    top = max(record.revision for record in candidates)
    current = [record for record in candidates if record.revision == top]
    if len({record.signature() for record in current}) > 1:
        return None, 'OPENING_VERSION_CONFLICT'
    return current[0], None


def confirmed_outcome(versions, as_of):
    """截至复核日已确认的最新实绩版次；右截尾留架不算确认。"""
    confirmed = [record for record in versions
                 if record.observed and record.outcome is not None
                 and record.result_day is not None and record.result_day <= as_of]
    if not confirmed:
        return None, False
    top = max(record.revision for record in confirmed)
    current = [record for record in confirmed if record.revision == top]
    if len({record.outcome for record in current}) > 1:
        return None, True
    return max(current, key=_sequence), False


def _changed_features(opening, actual):
    return any(getattr(opening, key) != getattr(actual, key) for key in MEASURE_KEYS)


def review_ticket(key, versions, as_of, reference, fit, verification, window):
    opening, problem = opening_version(versions)
    actual, conflict = confirmed_outcome(versions, as_of)
    estimate = upper = None
    same_version = False
    if opening is not None:
        scored = check_point(predict_one(fit, transform(opening, reference)), verification)
        estimate, upper = scored.estimate, scored.upper
        # 补报和改单同版：改单不进入估计，补报仍可核分，并照常认定当时是否漏报
        same_version = actual is not None and actual.revision > opening.revision and _changed_features(opening, actual)
    if opening is None:
        status, reason = '不可复核', problem
    elif conflict:
        status, reason = '实绩隔离', 'CONFLICTING_ACTUALS'
    elif actual is None:
        status, reason = '待确认', 'NO_CONFIRMED_ACTUAL'
    elif (actual.cohort, actual.day) != (opening.cohort, opening.day):
        status, reason = '实绩隔离', 'ACTUAL_MISMATCH'
    elif upper is None:
        status, reason = '人工判读', 'SPARSE_CALIBRATION'
    elif actual.outcome > upper:
        status, reason = '漏报', 'OVER_UPPER_BOUND'
    else:
        status, reason = '一致', 'WITHIN_INTERVAL'
    anchor = opening if opening is not None else min((row for row in versions if row.day in window),
                                                     default=None, key=_sequence)
    if anchor is None:
        anchor = min(versions, key=_sequence)
    return ReviewRow(key, anchor.cohort, anchor.day,
                     None if opening is None else opening.revision,
                     None if actual is None else actual.revision,
                     None if actual is None else actual.result_day,
                     same_version, estimate, upper,
                     None if actual is None else actual.outcome, status, reason)


def build_review(documents, as_of, reference, fit, verification, span=None):
    """对回放窗口内的单号出具漏报复核单：特征冻结在开场日，实绩确认截至复核日。"""
    window = span or WindowRule.standard().replay
    rows = []
    for key, versions in decode_versions(documents, as_of).items():
        opening, _problem = opening_version(versions)
        if opening is None:
            if not any(record.day in window for record in versions):
                continue
        elif opening.day not in window:
            continue
        rows.append(review_ticket(key, versions, as_of, reference, fit, verification, window))
    return ReviewSheet(as_of, tuple(sorted(rows, key=lambda row: (row.day, row.key))))
