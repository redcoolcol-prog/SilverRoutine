"""红藤秘弈记牌器的离线回归测试。"""

from svhp.activities.redvine.rules import Card, DeckTracker


def test_duplicate_hand_observations_are_idempotent() -> None:
    tracker = DeckTracker(character_index=6)
    moon, feather = Card(14, "moon"), Card(14, "feather")
    tracker.observe_hand([moon, feather])
    tracker.observe_hand([feather, moon])
    assert tracker.remaining_count == 50
    tracker.observe_hand(iter([moon, moon, feather]))
    tracker.observe_hand([feather])  # 中间帧漏识，重读后仍是原来的两张月 A
    tracker.observe_hand([feather, moon, moon])
    assert tracker.remaining_count == 49
    assert tracker.rank_counts()[14] == 1
    assert tracker.suit_counts() == {"star": 0, "moon": 24, "feather": 25, "rose": 0}
    tracker.reset_round()
    assert tracker.remaining_count == 52


def test_dye_moves_only_the_seen_copy_and_preserves_the_other() -> None:
    moon, rose = Card(7, "moon"), Card(7, "rose")
    tracker = DeckTracker([moon, moon, rose])
    tracker.observe_hand([moon, rose])
    assert tracker.apply_suit_convert([moon], "rose") == 1
    assert tracker.remaining_cards() == [moon]
    tracker.observe_hand([rose, rose])
    assert tracker.remaining_cards() == [moon]
    tracker.reset_round()
    assert tracker.suit_counts()["rose"] == 2
    tracker.observe_hand([rose, rose])
    assert tracker.remaining_cards() == [moon]


def test_destroy_after_dye_leaves_the_unseen_enhanced_copy_intact() -> None:
    bonus_rose = Card(7, "rose", bonus_chips=20)
    moon = Card(7, "moon")
    tracker = DeckTracker([bonus_rose, moon])
    tracker.observe_hand([moon])
    tracker.apply_suit_convert([moon], "rose")
    tracker.observe_hand([Card(7, "rose")])
    assert tracker.remaining_cards() == [bonus_rose]
    assert tracker.apply_destroy([Card(7, "rose")]) == 1
    assert tracker.remaining_cards() == [bonus_rose]


def test_stone_and_destroy_do_not_return_seen_cards_to_the_draw_pile() -> None:
    moon, rose = Card(2, "moon"), Card(3, "rose")
    stone = Card(2, "star", enhancement="stone", bonus_chips=50)
    tracker = DeckTracker([moon, moon, rose, rose])
    tracker.observe_hand([moon, rose])
    assert tracker.apply_stone_transform([moon, rose]) == 2
    assert tracker.remaining_cards() == [moon, rose]
    tracker.observe_hand([stone, stone])
    assert tracker.apply_destroy([stone]) == 1
    assert tracker.total_deck_size == 3
    assert tracker.remaining_cards() == [moon, rose]
    tracker.reset_round()
    assert tracker.remaining_cards().count(stone) == 1
    assert tracker.rank_counts() == {2: 1, 3: 1}
    tracker.mark_seen([moon, rose])
    assert tracker.remaining_cards() == [stone]


def test_observations_are_limited_to_available_copies_before_deck_changes() -> None:
    moon, rose = Card(9, "moon"), Card(9, "rose")
    tracker = DeckTracker([moon, rose])
    tracker.observe_hand([rose, rose])  # 额外的误识别不应预扣之后才染出的副本
    assert tracker.apply_suit_convert([moon], "rose") == 1
    assert tracker.remaining_cards() == [rose]
    tracker.observe_hand([rose, rose])
    assert tracker.remaining_count == 0
    tracker.reset_run([moon, moon])
    assert tracker.remaining_count == 2
    tracker.mark_seen([moon])
    assert tracker.apply_destroy([moon]) == 1
    assert tracker.remaining_cards() == [moon]
