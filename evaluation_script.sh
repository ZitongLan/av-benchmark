python3 evaluate_fairplay_case.py \
    --video_dir ../MMAudio/dataset/FAIR-Play/videos \
    --gt_audio_dir ../MMAudio/dataset/FAIR-Play/audios/binaural_audios \
    --pred_audio_dir ../MMAudio/dataset/fairplay_zero_shot/generated_audios \
    --work_dir ./evaluation_results \
    --file_limit 100 \
    --audio_length 8
