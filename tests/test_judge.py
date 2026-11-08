from workers.judge_dev import split_by_video


def test_split_by_video_keeps_videos_whole_and_is_deterministic() -> None:
    videos = [f"v{i}" for i in range(10)] * 3
    test = split_by_video(videos, test_share=0.2, seed=0)
    assert len(test) == 2 and test == split_by_video(videos, test_share=0.2, seed=0)
    assert test <= set(videos)
