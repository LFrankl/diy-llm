from __future__ import annotations

import argparse
import glob
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

from tokenizers import Tokenizer, decoders, normalizers, pre_tokenizers, processors
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from transformers import PreTrainedTokenizerFast


# 项目根目录。脚本默认以仓库根目录为基准去找数据和保存产物。
ROOT_DIR = Path(__file__).resolve().parents[1]
# 默认从 dataset 目录下收集所有 JSONL 文件参与训练。
DEFAULT_DATASET_GLOBS = ("dataset/*.jsonl",)
# 默认把 tokenizer 产物保存到 artifacts/tokenizer。
DEFAULT_OUTPUT_DIR = ROOT_DIR / "artifacts" / "tokenizer"
# 当前采用更适合中英混合语料的 metaspace BPE，而不是 byte-level BPE。
TOKENIZER_BACKEND = "metaspace_bpe"
# 与后续语言模型训练强相关的特殊 Token 统一在这里定义，避免散落在代码各处。
SPECIAL_TOKENS = {
    "unk_token": "<unk>",
    "pad_token": "<pad>",
    "bos_token": "<bos>",
    "eos_token": "<eos>",
    "mask_token": "<mask>",
}


@dataclass(frozen=True)
class Config:
    """训练和评估分词器所需的全部超参数。"""

    dataset_inputs: tuple[str, ...]
    output_dir: Path
    text_key: str
    vocab_size: int
    min_frequency: int
    limit_alphabet: int
    batch_size: int
    preview_samples: int
    eval_samples: int
    model_max_length: int


CONFIG = Config(
    dataset_inputs=DEFAULT_DATASET_GLOBS,
    output_dir=DEFAULT_OUTPUT_DIR,
    text_key="text",
    vocab_size=32768,
    min_frequency=2,
    limit_alphabet=6000,
    batch_size=1024,
    preview_samples=3,
    eval_samples=128,
    model_max_length=4096,
)


def parse_args() -> Config:
    """解析命令行参数，并覆盖默认配置。"""

    parser = argparse.ArgumentParser(description="Train and evaluate a BPE tokenizer from JSONL datasets.")
    parser.add_argument(
        "--dataset",
        dest="dataset_inputs",
        nargs="+",
        default=list(DEFAULT_DATASET_GLOBS),
        help="JSONL file paths or glob patterns. Defaults to dataset/*.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Directory used to save tokenizer artifacts. Defaults to {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument("--text-key", default="text", help="JSON field containing the training text.")
    parser.add_argument("--vocab-size", type=int, default=32768, help="Target BPE vocabulary size.")
    parser.add_argument("--min-frequency", type=int, default=2, help="Minimum pair frequency kept during training.")
    parser.add_argument(
        "--limit-alphabet",
        type=int,
        default=6000,
        help="Upper bound for additional characters kept in the alphabet. Chinese corpora usually need a much larger value.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1024,
        help="Number of texts yielded per batch while streaming the JSONL files.",
    )
    parser.add_argument(
        "--preview-samples",
        type=int,
        default=3,
        help="Number of encode/decode examples printed during evaluation.",
    )
    parser.add_argument(
        "--eval-samples",
        type=int,
        default=128,
        help="Number of dataset samples used for tokenizer sanity checks.",
    )
    parser.add_argument(
        "--model-max-length",
        type=int,
        default=4096,
        help="Value written into tokenizer_config.json for downstream use.",
    )
    args = parser.parse_args()

    return Config(
        dataset_inputs=tuple(args.dataset_inputs),
        output_dir=Path(args.output_dir).resolve(),
        text_key=args.text_key,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        limit_alphabet=args.limit_alphabet,
        batch_size=args.batch_size,
        preview_samples=args.preview_samples,
        eval_samples=args.eval_samples,
        model_max_length=args.model_max_length,
    )


def resolve_dataset_files(dataset_inputs: Sequence[str]) -> list[Path]:
    """把命令行传入的路径或 glob 模式解析成实际存在的 JSONL 文件列表。"""

    files: list[Path] = []
    seen: set[Path] = set()

    for dataset_input in dataset_inputs:
        input_path = Path(dataset_input)
        # 允许用户既传相对路径，也传绝对路径。
        if not input_path.is_absolute():
            input_path = ROOT_DIR / input_path

        matches: list[Path] = []
        if input_path.exists() and input_path.is_file():
            matches = [input_path.resolve()]
        else:
            # 不存在时按 glob 处理，便于一次传入 dataset/*.jsonl 这类模式。
            matches = [Path(path).resolve() for path in glob.glob(str(input_path), recursive=True)]

        for match in sorted(matches):
            if match.suffix != ".jsonl":
                continue
            if match not in seen:
                seen.add(match)
                files.append(match)

    if not files:
        patterns = ", ".join(dataset_inputs)
        raise FileNotFoundError(f"No JSONL files matched: {patterns}")

    return files


def iter_jsonl_texts(dataset_files: Sequence[Path], text_key: str) -> Iterator[str]:
    """按流式方式逐条读取 JSONL 中的文本，避免把大数据集一次性加载到内存。"""

    for dataset_file in dataset_files:
        with dataset_file.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue

                try:
                    payload = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {dataset_file}:{line_number}") from exc

                value = payload.get(text_key)
                if isinstance(value, str):
                    text = value.strip()
                elif isinstance(value, list):
                    # 兼容少量把文本拆成字符串列表的场景，这里直接拼接后参与训练。
                    text = "".join(item for item in value if isinstance(item, str)).strip()
                else:
                    continue

                if text:
                    yield text


def iter_text_batches(
    dataset_files: Sequence[Path],
    text_key: str,
    batch_size: int,
    counter: dict[str, int],
) -> Iterator[list[str]]:
    """把流式文本组装成小批次，供 tokenizer.train_from_iterator 逐批消费。"""

    batch: list[str] = []

    for text in iter_jsonl_texts(dataset_files, text_key):
        batch.append(text)
        counter["examples"] += 1
        if len(batch) >= batch_size:
            yield batch
            batch = []

    if batch:
        yield batch


def collect_sample_texts(dataset_files: Sequence[Path], text_key: str, limit: int) -> list[str]:
    """从训练语料头部抽取一小批样本，用于训练后的 sanity check。"""

    samples: list[str] = []
    for text in iter_jsonl_texts(dataset_files, text_key):
        samples.append(text)
        if len(samples) >= limit:
            break
    return samples


def build_tokenizer() -> Tokenizer:
    """
    构建一个裸的 BPE tokenizer。

    这里采用 metaspace 预分词：
    1. 空格会被显式替换成一个可学习符号，行为更接近 SentencePiece。
    2. 中文字符会以 Unicode 字符而不是 UTF-8 字节参与训练，速度通常更快。
    3. 训练出的 token 更可读，中文解码时也更不容易出现奇怪的碎片。
    """

    tokenizer = Tokenizer(BPE(unk_token=SPECIAL_TOKENS["unk_token"]))
    # NFC 只做规范等价归一化，尽量保留原始中文标点形态。
    tokenizer.normalizer = normalizers.Sequence([normalizers.NFC()])
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(
        replacement="▁",
        prepend_scheme="never",
        split=False,
    )
    tokenizer.decoder = decoders.Metaspace(
        replacement="▁",
        prepend_scheme="never",
    )
    return tokenizer


def display_path(path: Path) -> str:
    """尽量把路径显示成相对仓库路径；如果不在仓库内，就保留绝对路径。"""

    try:
        return str(path.relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


def save_training_metadata(dataset_files: Sequence[Path], trained_examples: int, tokenizer: PreTrainedTokenizerFast) -> None:
    """额外保存一份训练配置，方便后续回溯 tokenizer 是怎么训出来的。"""

    metadata = {
        "dataset_files": [display_path(path) for path in dataset_files],
        "tokenizer_backend": TOKENIZER_BACKEND,
        "text_key": CONFIG.text_key,
        "requested_vocab_size": CONFIG.vocab_size,
        "trained_vocab_size": tokenizer.vocab_size,
        "min_frequency": CONFIG.min_frequency,
        "limit_alphabet": CONFIG.limit_alphabet,
        "trained_examples": trained_examples,
        "special_tokens": SPECIAL_TOKENS,
        "model_max_length": CONFIG.model_max_length,
    }
    metadata_path = CONFIG.output_dir / "training_config.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def train_tokenizer():
    """从 JSONL 数据集训练 BPE 分词器，定义特殊 Token，保存为标准格式。"""
    dataset_files = resolve_dataset_files(CONFIG.dataset_inputs)
    CONFIG.output_dir.mkdir(parents=True, exist_ok=True)

    print("Training tokenizer from:")
    for dataset_file in dataset_files:
        print(f"  - {display_path(dataset_file)}")

    tokenizer = build_tokenizer()
    trainer = BpeTrainer(
        vocab_size=CONFIG.vocab_size,
        min_frequency=CONFIG.min_frequency,
        show_progress=True,
        # 先把特殊 Token 固定注入词表，保证它们拥有稳定 id。
        special_tokens=list(SPECIAL_TOKENS.values()),
        # metaspace 方案直接在真实字符层面训练，不再强行展开完整字节字母表。
        limit_alphabet=CONFIG.limit_alphabet,
    )

    counter = {"examples": 0}
    # 这里不是把整个数据集读进列表，而是边读取边训练，适合大 JSONL。
    tokenizer.train_from_iterator(
        iter_text_batches(dataset_files, CONFIG.text_key, CONFIG.batch_size, counter),
        trainer=trainer,
    )

    bos_token = SPECIAL_TOKENS["bos_token"]
    eos_token = SPECIAL_TOKENS["eos_token"]
    pad_token = SPECIAL_TOKENS["pad_token"]

    bos_id = tokenizer.token_to_id(bos_token)
    eos_id = tokenizer.token_to_id(eos_token)
    pad_id = tokenizer.token_to_id(pad_token)

    if bos_id is None or eos_id is None or pad_id is None:
        raise RuntimeError("Special tokens were not added correctly during tokenizer training.")

    # 给单句/句对编码统一补上 bos/eos，减少后续训练脚本重复处理这些细节。
    tokenizer.post_processor = processors.TemplateProcessing(
        single=f"{bos_token} $A {eos_token}",
        pair=f"{bos_token} $A {eos_token} $B:1 {eos_token}:1",
        special_tokens=[(bos_token, bos_id), (eos_token, eos_id)],
    )
    # 启用 padding，方便后续直接在 batched 编码中使用。
    tokenizer.enable_padding(pad_id=pad_id, pad_token=pad_token)

    # 包装成 Hugging Face 标准 Fast tokenizer，后面可直接被 transformers 加载。
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        model_max_length=CONFIG.model_max_length,
        clean_up_tokenization_spaces=False,
        **SPECIAL_TOKENS,
    )
    fast_tokenizer.save_pretrained(CONFIG.output_dir)
    # 额外导出 vocab/merges，便于直接查看 BPE 词表结构。
    tokenizer.model.save(str(CONFIG.output_dir))
    save_training_metadata(dataset_files, counter["examples"], fast_tokenizer)

    print(f"Finished tokenizer training. Examples: {counter['examples']}")
    print(f"Saved tokenizer to: {CONFIG.output_dir}")


def eval_tokenizer():
    """
    对训练完成的 tokenizer 做基础自检。

    当前评估不是严格 benchmark，而是回答三个简单问题：
    1. tokenizer 能否被正常重新加载；
    2. 平均切分粒度是否大致合理；
    3. 编码后再解码，结果是否符合预期。
    """

    dataset_files = resolve_dataset_files(CONFIG.dataset_inputs)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(CONFIG.output_dir)
    samples = collect_sample_texts(dataset_files, CONFIG.text_key, CONFIG.eval_samples)

    if not samples:
        raise ValueError("No usable texts found for tokenizer evaluation.")

    # 逐条编码而不是批量编码，避免 padding 对统计结果造成干扰。
    encoded_batch = [tokenizer.encode(sample, add_special_tokens=False) for sample in samples]
    total_chars = sum(len(sample) for sample in samples)
    total_tokens = sum(len(token_ids) for token_ids in encoded_batch)
    avg_chars_per_token = total_chars / max(total_tokens, 1)
    avg_tokens_per_sample = total_tokens / len(samples)
    unk_id = tokenizer.unk_token_id
    unk_tokens = 0 if unk_id is None else sum(token_id == unk_id for token_ids in encoded_batch for token_id in token_ids)
    unk_ratio = unk_tokens / max(total_tokens, 1)

    print("Tokenizer evaluation summary:")
    print(f"  vocab_size: {tokenizer.vocab_size}")
    print(f"  special_tokens: {tokenizer.special_tokens_map}")
    print(f"  eval_samples: {len(samples)}")
    print(f"  avg_chars_per_token: {avg_chars_per_token:.4f}")
    print(f"  avg_tokens_per_sample: {avg_tokens_per_sample:.2f}")
    print(f"  unk_tokens: {unk_tokens}")
    print(f"  unk_ratio: {unk_ratio:.6f}")

    for index, sample in enumerate(samples[: CONFIG.preview_samples], start=1):
        # 打印具体样例，便于人工观察中文、标点、特殊 Token 的切分效果。
        encoded = tokenizer(sample, add_special_tokens=True)
        decoded = tokenizer.decode(encoded["input_ids"], skip_special_tokens=False)
        print(f"\n[Sample {index}]")
        print(f"text: {sample}")
        print(f"ids: {encoded['input_ids']}")
        print(f"tokens: {tokenizer.convert_ids_to_tokens(encoded['input_ids'])}")
        print(f"decoded: {decoded}")


def main():
    """命令行入口。先训练，再立即做一次最基本的评估。"""

    global CONFIG
    CONFIG = parse_args()
    train_tokenizer()
    eval_tokenizer()


if __name__ == "__main__":
    main()
