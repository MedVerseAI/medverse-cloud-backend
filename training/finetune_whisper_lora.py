import argparse
import csv
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import evaluate
import torch
from datasets import Audio, Dataset
from faster_whisper import WhisperModel
from peft import LoraConfig, get_peft_model
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def load_hf_dataset(dataset_dir: Path) -> Dataset:
    metadata_path = dataset_dir / "metadata.csv"
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.csv not found at {metadata_path}")

    rows: list[dict[str, str]] = []
    with metadata_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            audio_path = dataset_dir / row["file_name"]
            if audio_path.exists() and audio_path.stat().st_size > 0:
                rows.append({
                    "audio": str(audio_path),
                    "transcription": row["transcription"],
                    "language": (row.get("language") or "en").strip().lower() or "en",
                })

    if not rows:
        raise RuntimeError(f"No valid audio rows found in {metadata_path}")

    dataset = Dataset.from_list(rows)
    return dataset.cast_column("audio", Audio(sampling_rate=16000))


def convert_to_ct2(merged_hf_dir: Path, output_ct2_dir: Path, quantization: str) -> None:
    if output_ct2_dir.exists():
        shutil.rmtree(output_ct2_dir)

    cmd = [
        sys.executable,
        "-m",
        "ctranslate2.converters.transformers",
        "--model",
        str(merged_hf_dir),
        "--output_dir",
        str(output_ct2_dir),
        "--quantization",
        quantization,
        "--force",
    ]
    print("Running CTranslate2 conversion:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    for fname in (
        "tokenizer.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "vocab.json",
        "merges.txt",
        "normalizer.json",
        "special_tokens_map.json",
        "added_tokens.json",
    ):
        src = merged_hf_dir / fname
        if src.exists():
            shutil.copy2(src, output_ct2_dir / fname)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune multilingual Whisper with PEFT LoRA for EN + MSA/Egyptian Arabic."
    )
    parser.add_argument("--dataset-dir", default="training/medical_dataset")
    parser.add_argument("--base-model", default="openai/whisper-small")
    parser.add_argument("--output-ct2-dir", default="custom_medical_whisper_ct2")
    parser.add_argument("--work-dir", default="training/whisper_lora_work")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--quantization", default="int8")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    work_dir = Path(args.work_dir)
    output_ct2_dir = Path(args.output_ct2_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    raw_dataset = load_hf_dataset(dataset_dir)
    split = raw_dataset.train_test_split(test_size=0.1, seed=42)

    processor = WhisperProcessor.from_pretrained(args.base_model)

    def prepare_batch(batch: dict[str, Any]) -> dict[str, Any]:
        audio = batch["audio"]
        batch["input_features"] = processor.feature_extractor(
            audio["array"], sampling_rate=audio["sampling_rate"]
        ).input_features[0]
        if not args.base_model.endswith(".en"):
            processor.tokenizer.set_prefix_tokens(language=batch["language"], task="transcribe")
        batch["labels"] = processor.tokenizer(batch["transcription"]).input_ids
        return batch

    tokenized_train = split["train"].map(
        prepare_batch, remove_columns=split["train"].column_names
    )
    tokenized_eval = split["test"].map(
        prepare_batch, remove_columns=split["test"].column_names
    )

    model = WhisperForConditionalGeneration.from_pretrained(args.base_model)
    model.config.use_cache = False
    # Never lock multilingual Whisper to English-only tokens during Arabic/code-switched training
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.generation_config.forced_decoder_ids = None
    model.generation_config.suppress_tokens = []
    if not args.base_model.endswith(".en"):
        model.generation_config.language = None
        model.generation_config.task = "transcribe"

    # Omit task_type so PEFT passes Whisper's input_features instead of expecting input_ids
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )
    wer_metric = evaluate.load("wer")

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        wer = 100.0 * wer_metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer}

    use_fp16 = torch.cuda.is_available()
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(work_dir / "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=50,
        num_train_epochs=args.epochs,
        eval_strategy="epoch",
        save_strategy="epoch",
        fp16=use_fp16,
        predict_with_generate=True,
        generation_max_length=128,
        logging_steps=25,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        remove_unused_columns=False,
        label_names=["labels"],
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        processing_class=processor.feature_extractor,
    )

    trainer.train()
    eval_metrics = trainer.evaluate()
    print("Final evaluation metrics:", eval_metrics)

    merged_hf_dir = work_dir / "merged_hf"
    merged_model = model.merge_and_unload()
    merged_model.config.use_cache = True
    merged_model.save_pretrained(str(merged_hf_dir))
    processor.save_pretrained(str(merged_hf_dir))

    convert_to_ct2(merged_hf_dir, output_ct2_dir, args.quantization)

    ct2_model = WhisperModel(str(output_ct2_dir), device="cpu", compute_type=args.quantization)
    del ct2_model
    print(f"Successfully exported and verified CTranslate2 model at {output_ct2_dir.resolve()}")


if __name__ == "__main__":
    main()
