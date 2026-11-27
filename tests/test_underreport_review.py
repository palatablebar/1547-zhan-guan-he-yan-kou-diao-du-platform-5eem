import pytest
from venuegate.arrival_exposure.service import fit_features, transform, transform_windows
from venuegate.entry import app
from venuegate.entry_rotations.service import load_samples
from venuegate.gate_backtest.review import build_review, decode_versions, opening_version
from venuegate.gate_backtest.service import check_point, prepare_verification
from venuegate.pipeline import execute, open_fixture, preview
from venuegate.ticket_windows.service import build_windows
from venuegate.visitor_counts.service import fit_model, predict, predict_one

VERDICTS = {'漏报', '一致', '待确认', '不可复核', '实绩隔离', '人工判读'}


@pytest.fixture(scope='module')
def frozen():
    sample = open_fixture()
    intake = load_samples(sample['records'], sample['as_of'])
    windows = build_windows(intake.entries)
    reference = fit_features(windows.train)
    prepared = transform_windows(windows, reference)
    kernel = fit_model(prepared.train, reference.fingerprint)
    verification = prepare_verification(predict(kernel, prepared.calibration, reference.fingerprint))
    return reference, kernel, verification


def ticket(key, day, received, revision, **extra):
    base = {'key': key, 'cohort': '展馆北门', 'day': day, 'received': received, 'revision': revision,
            'reservations': 300, 'school_groups': 10, 'rain_mm': 5, 'turnstiles': 8,
            'transfer_min': 30, 'bus_eta': 20}
    base.update(extra)
    return base


def only_row(frozen, documents, as_of=96):
    sheet = build_review(documents, as_of, *frozen)
    (row,) = sheet.rows
    assert sheet.as_of == as_of
    return row


def test_post_opening_edit_cannot_hide_underreport(frozen):
    # TRAP-45: 补报和改单同版时，用开场日已收到的特征认定当时漏报
    reference, kernel, verification = frozen
    opening = ticket('VG-R1', 70, 70, 1, reservations=30, turnstiles=14)
    edited = ticket('VG-R1', 70, 75, 2, reservations=440, turnstiles=2, outcome=600, result_day=76)
    row = only_row(frozen, [opening, edited])
    assert row.status == '漏报' and row.reason == 'OVER_UPPER_BOUND'
    assert (row.feature_revision, row.outcome_revision) == (1, 2)
    assert row.same_version and row.outcome == 600
    versions = decode_versions([opening, edited], 96)['VG-R1']
    opening_record, _ = opening_version(versions)
    assert opening_record.reservations == 30
    expected = check_point(predict_one(kernel, transform(opening_record, reference)), verification)
    assert (row.estimate, row.upper) == (expected.estimate, expected.upper)
    edited_record = max(versions, key=lambda record: record.revision)
    masked = check_point(predict_one(kernel, transform(edited_record, reference)), verification)
    assert masked.estimate > row.estimate  # 开场后改单会让漏报看似减少


def test_late_supplement_without_edit_still_scores(frozen):
    opening = ticket('VG-R2', 70, 70, 1)
    supplement = ticket('VG-R2', 70, 80, 2, outcome=250, result_day=82)
    row = only_row(frozen, [opening, supplement])
    assert not row.same_version
    assert row.outcome_revision == 2 and row.status in ('漏报', '一致')


def test_late_confirmation_counts_but_future_confirmation_waits(frozen):
    late = ticket('VG-R3', 70, 70, 1, outcome=250, result_day=90)
    row = only_row(frozen, [late])
    assert row.status in ('漏报', '一致') and row.outcome_day == 90
    pending = ticket('VG-R3', 70, 70, 1, outcome=250, result_day=97)
    row = only_row(frozen, [pending])
    assert row.status == '待确认' and row.reason == 'NO_CONFIRMED_ACTUAL'
    assert row.outcome_revision is None


def test_mismatched_entrance_or_day_isolates_actual(frozen):
    # TRAP-46: 入口或工日对不上的实绩隔离
    opening = ticket('VG-R4', 70, 70, 1)
    wrong_zone = ticket('VG-R4', 70, 72, 2, cohort='西登录厅', outcome=250, result_day=73)
    row = only_row(frozen, [opening, wrong_zone])
    assert row.status == '实绩隔离' and row.reason == 'ACTUAL_MISMATCH'
    wrong_day = ticket('VG-R4', 71, 72, 2, outcome=250, result_day=73)
    row = only_row(frozen, [opening, wrong_day])
    assert row.status == '实绩隔离' and row.reason == 'ACTUAL_MISMATCH'


def test_conflicting_confirmed_actuals_are_isolated(frozen):
    opening = ticket('VG-R6', 70, 70, 1)
    first = ticket('VG-R6', 70, 72, 2, outcome=250, result_day=73)
    second = ticket('VG-R6', 70, 73, 2, outcome=260, result_day=74)
    row = only_row(frozen, [opening, first, second])
    assert row.status == '实绩隔离' and row.reason == 'CONFLICTING_ACTUALS'


def test_missing_opening_version_is_not_reviewable(frozen):
    # TRAP-47: 缺开场版本记不可复核，实绩侧版次仍保留
    late = ticket('VG-R5', 70, 73, 1, outcome=250, result_day=74)
    row = only_row(frozen, [late])
    assert row.status == '不可复核' and row.reason == 'NO_OPENING_VERSION'
    assert row.feature_revision is None and row.estimate is None
    assert row.outcome_revision == 1 and row.outcome == 250


def test_conflicting_opening_versions_are_not_reviewable(frozen):
    first = ticket('VG-RB', 70, 70, 1, reservations=120)
    second = ticket('VG-RB', 70, 70, 1, reservations=121, outcome=250, result_day=72)
    row = only_row(frozen, [first, second])
    assert row.status == '不可复核' and row.reason == 'OPENING_VERSION_CONFLICT'
    assert row.feature_revision is None and row.estimate is None


def test_records_outside_replay_window_are_not_listed(frozen):
    opening = ticket('VG-RC', 50, 50, 1, outcome=250, result_day=52)
    assert build_review([opening], 96, *frozen).rows == ()


def test_censored_actual_does_not_confirm(frozen):
    opening = ticket('VG-RA', 70, 70, 1)
    censored = ticket('VG-RA', 70, 72, 2, outcome=250, result_day=73, observed=False)
    row = only_row(frozen, [opening, censored])
    assert row.status == '待确认'


def test_same_review_day_reordered_inputs_give_identical_sheet(frozen):
    documents = [ticket('VG-R7', 70, 70, 1), ticket('VG-R7', 70, 75, 2, outcome=250, result_day=76),
                 ticket('VG-R8', 71, 71, 1, outcome=180, result_day=72),
                 ticket('VG-R9', 72, 74, 1), ticket('VG-R9', 72, 75, 2, outcome=190, result_day=76)]
    forward = build_review(documents, 96, *frozen)
    backward = build_review(list(reversed(documents)), 96, *frozen)
    assert forward == backward
    assert [row.key for row in forward.rows] == ['VG-R7', 'VG-R8', 'VG-R9']


def test_workbench_lists_underreport_review_with_both_revisions():
    stage = preview()['sections'][4]
    assert stage['key'] == 'gate_backtest' and stage['review_title'] == '漏报复核单'
    rows = stage['review_rows']
    assert len(rows) == 32 and '漏报' in stage['summary']
    assert rows == sorted(rows, key=lambda row: (row['开场日'], row['单号']))
    assert all(row['判定'] in VERDICTS for row in rows)
    verdicts = {row['判定'] for row in rows}
    assert '不可复核' in verdicts and '漏报' in verdicts
    for row in rows:
        if row['判定'] == '漏报':
            assert row['实绩'] > row['区间上限'] and row['特征版次'] and row['实绩版次']
        if row['判定'] == '不可复核':
            assert row['特征版次'] is None and row['估计'] is None


def test_review_sheet_stable_when_input_reordered():
    dataset = open_fixture()
    forward = execute(dataset['records'])
    backward = execute(list(reversed(dataset['records'])))
    assert forward['sections'][4]['review_rows'] == backward['sections'][4]['review_rows']


def test_stage_endpoint_exposes_review_sheet():
    found = app.test_client().get('/api/venuegate/stages/gate_backtest').get_json()
    assert found['review_title'] == '漏报复核单' and len(found['review_rows']) == 32
    row = next(item for item in found['review_rows'] if item['判定'] == '漏报')
    assert {'特征版次', '实绩版次', '补报改单同版', '判定'} <= row.keys()
