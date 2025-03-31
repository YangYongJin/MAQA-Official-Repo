# keep this data secret
API_KEY=YOUR_API_KEY
# dataset
DATA_FILENAME=MAQA_world_knowledge_nq
# the model
MODEL=gpt-4-turbo
# path for request file
REQUEST_NAME=requests/request_${DATA_FILENAME}.jsonl
# set your own output file path
OUT_FILE=GPT_gen/${DATA_FILENAME}_response

python oai/format_oai.py \
  --data_path datasets \
  --data_filename $DATA_FILENAME \
  --request_form $REQUEST_NAME \
  --model $MODEL \
  --max_tokens 1024 \
  --temperature 0.99 \
  --num_choices 1 \
  --task_type request && \
python oai/api_request_parallel_processor.py \
  --requests_filepath $REQUEST_NAME \
  --save_filepath "${OUT_FILE}_raw.jsonl" \
  --request_url https://api.openai.com/v1/chat/completions \
  --api_key $API_KEY \
  --max_requests_per_minute 3000 \
  --max_tokens_per_minute 2400000 \
  --max_attempts 10 \
  --logging_level 20 && \
python oai/format_oai.py \
  --data_path data/$data \
  --data $data \
  --data_split $SPLIT \
  --raw_output "${OUT_FILE}_raw.jsonl" \
  --filtered_output "${OUT_FILE}.jsonl" \
  --task_type filter
