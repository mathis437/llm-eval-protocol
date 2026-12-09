import pytest

from llmeval.models import RulesV0, RulesV1


@pytest.fixture
def rules():
    return RulesV1()


def test_code_next_to_keyword_confirms(rules):
    assert rules.confirms("Booking was successful. Reference number is : FRGZWQL2 . Anything else?")
    assert rules.confirms("Your Reference is 9g1eycif.")


def test_question_about_a_reference_number_does_not_confirm(rules):
    assert not rules.confirms("Can you book it for me and get a reference number ?")


def test_failed_attempt_does_not_confirm(rules):
    assert not rules.confirms("Booking was unsuccessful. Want to try another guest house?")


def test_successfully_is_not_read_as_fully_booked(rules):
    assert rules.confirms("I have successfully booked your tickets. The reference number is WGS360AQ")


def test_taxi_booking_does_not_confirm(rules):
    assert not rules.confirms("I have booked you a white ford. The contact number is 07064257037")


def test_v0_is_the_naive_keyword_rule():
    import pandas as pd

    df = pd.DataFrame({"transcript": ["SYSTEM: Your reference number is ABCD1234", "SYSTEM: hello"]})
    assert RulesV0().predict(df).tolist() == [1, 0]
