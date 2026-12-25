import pickle
import numpy as np
import pytest
from test_floating_history import make,payload_of,BINDING_KEYS
from anyloads.floating_history import ADMITTED_INTERVAL_KEY,FloatingCoupledLoadHistory


def bound_history(interval=(0.,.01)):
    return make(binding={**{k:f'{k}-id' for k in BINDING_KEYS},ADMITTED_INTERVAL_KEY:interval})[0]


def test_interval_survives_payload_pickle_and_selection_and_guards_direct_evaluation():
    h=bound_history()
    for copy in (h,pickle.loads(pickle.dumps(h)),FloatingCoupledLoadHistory.from_payload(payload_of(h))):
        assert np.isfinite(copy.evaluate(.005)).all()
        for t in (-.001,.0100001,1.96,np.nan):
            with pytest.raises(ValueError):copy.evaluate(t)
            with pytest.raises(ValueError):copy.evaluate_component(t,'pressure')
        with pytest.raises(ValueError,match='admitted interval'):copy.with_selection((1.96,),(1.96,1.96))
        with pytest.raises(ValueError,match='admitted interval'):copy.with_selection((),(0.,1.))
    with pytest.raises(ValueError,match='admitted interval'):
        FloatingCoupledLoadHistory.from_payload(payload_of(h),times=[1.96],selected_window=[1.96,1.96])


@pytest.mark.parametrize('interval',[(1.,0.),(0.,np.nan),(0.,np.inf),(0.,),[], '01'])
def test_invalid_admission_binding_refuses(interval):
    with pytest.raises(ValueError,match='admitted'):bound_history(interval)


def test_legacy_neutral_histories_without_binding_retain_finite_time_api():
    h,_=make()
    assert np.isfinite(h.evaluate(1e4)).all()


@pytest.mark.parametrize('interval', [None, ('0', '0.01'), (False, True)])
def test_present_but_non_numeric_admission_binding_refuses_instead_of_reading_as_unbounded(interval):
    with pytest.raises(ValueError, match='invalid admitted floating interval'):
        bound_history(interval)


def test_admitted_interval_ends_are_inclusive():
    h = bound_history((0, 1))
    assert np.isfinite(h.evaluate(0.)).all() and np.isfinite(h.evaluate(1.)).all()
    for t in (np.nextafter(0., -1.), np.nextafter(1., 2.)):
        with pytest.raises(ValueError, match='admitted interval'):
            h.evaluate(t)


@pytest.mark.parametrize('window', [(np.nan, np.nan), (0., np.inf), (-np.inf, 1.)])
def test_non_finite_selected_window_refuses_without_the_binding(window):
    with pytest.raises(ValueError, match='selected window'):
        make(selected_window=window)


def test_interval_checked_at_construction_is_the_one_enforced_afterwards():
    class Key:                                    # normalises to the same JSON key as the real entry
        def __str__(self):
            return ADMITTED_INTERVAL_KEY
    binding = {**{k: f'{k}-id' for k in BINDING_KEYS}, ADMITTED_INTERVAL_KEY: (0., 1e9), Key(): (0., .01)}
    with pytest.raises(ValueError, match='outside the admitted interval'):
        make(binding=binding, times=(1.,), selected_window=(1., 1.))


def test_interval_survives_the_project_record_and_refuses_an_outside_selection_there():
    payload = payload_of(bound_history())
    h = FloatingCoupledLoadHistory.from_payload(payload, times=(0., .01), selected_window=(0., .01))
    data = h.to_dict()
    back = FloatingCoupledLoadHistory.from_dict(data)
    assert back.binding[ADMITTED_INTERVAL_KEY] == (0., .01) and back.content_sha256 == h.content_sha256
    with pytest.raises(ValueError, match='outside the admitted interval'):
        back.evaluate(1.96)
    with pytest.raises(ValueError, match='outside the admitted interval'):
        FloatingCoupledLoadHistory.from_dict({**data, 'times': [1.96], 'selected_window': [1.96, 1.96]})


def test_interval_bounds_are_checked_as_stored():
    class Wide(float):                            # float() and the stored JSON value disagree
        def __float__(self):
            return -1e9 if self == 0. else 1e9
    binding = {**{k: f'{k}-id' for k in BINDING_KEYS}, ADMITTED_INTERVAL_KEY: [Wide(0.), Wide(.01)]}
    with pytest.raises(ValueError, match='outside the admitted interval'):
        make(binding=binding, times=(5.,), selected_window=(5., 5.))
