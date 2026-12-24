## Decoder-only models

### Zero-shot (`zs`)

```bash
python zs/translategemma_12b_it.py
python zs/translategemma_4b_it.py
python zs/gemma_3_12b_it.py
python zs/gemma_3_4b_it.py
python zs/qwen3_8b.py
```

### One-shot (`os`)

```bash
python os/translategemma_12b_it.py
python os/translategemma_4b_it.py
python os/gemma_3_12b_it.py
python os/gemma_3_4b_it.py
python os/qwen3_8b.py
```

### Few-shot (`fs`)

```bash
python fs/translategemma_12b_it.py
python fs/translategemma_4b_it.py
python fs/gemma_3_12b_it.py
python fs/gemma_3_4b_it.py
python fs/qwen3_8b.py
```

### Sanskrit and English (`se/r1`)

```bash
python se/r1/translategemma_12b_it.py
python se/r1/translategemma_4b_it.py
python se/r1/gemma_3_12b_it.py
python se/r1/gemma_3_4b_it.py
python se/r1/qwen3_8b.py
```

### Sanskrit, English and Hindi (`seh/r1`)

```bash
python seh/r1/translategemma_12b_it.py
python seh/r1/translategemma_4b_it.py
python seh/r1/gemma_3_12b_it.py
python seh/r1/gemma_3_4b_it.py
python seh/r1/qwen3_8b.py
```

### Sanskrit and Hindi (`sh/r1`)

```bash
python sh/r1/translategemma_12b_it.py
python sh/r1/translategemma_4b_it.py
python sh/r1/gemma_3_12b_it.py
python sh/r1/gemma_3_4b_it.py
python sh/r1/qwen3_8b.py
```

### Sanskrit, Hindi and English (`she/r1`)

```bash
python she/r1/translategemma_12b_it.py
python she/r1/translategemma_4b_it.py
python she/r1/gemma_3_12b_it.py
python she/r1/gemma_3_4b_it.py
python she/r1/qwen3_8b.py
```

## Encoder-decoder models

MADLAD-400 uses the Hindi target prefix `<2hi>`.

```bash
python nmt/madlad400_3b_mt.py
python nmt/madlad400_7b_mt.py
```
