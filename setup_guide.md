# Chạy `vllm-deer.py` trên Windows

Hướng dẫn này ghi lại cách đã cài và chạy được DEER trên chính máy này. Làm lần lượt từ trên xuống. Mỗi bước có dòng lệnh và dòng chữ bạn phải thấy trước khi sang bước sau.

Mọi lệnh chạy trong PowerShell, thư mục làm việc là thư mục chứa file `vllm-deer.py`:

```powershell
cd "C:\Users\Kiosk AI\Desktop\longpip\deer\DEER"
```

Trên máy khác, đổi đường dẫn cho đúng chỗ bạn để source. Phần còn lại giữ nguyên.

## Máy đã chạy được

Đối chiếu máy bạn với bảng này trước khi cài. Số liệu lấy từ `nvidia-smi` và từ môi trường `.venv-vllm` đang dùng.

| Hạng mục | Máy này |
| --- | --- |
| Hệ điều hành | Windows 11 (bản 10.0.26100) |
| GPU | NVIDIA GeForce RTX 5060 Ti |
| VRAM | 16311 MiB (16 GB) |
| Compute capability | 12.0 (Blackwell, kiến trúc `sm_120`) |
| Driver NVIDIA | 610.88 |
| CUDA Version trên `nvidia-smi` | 13.3. Đây là mức CUDA mà **driver** hỗ trợ, không phải bộ CUDA cài trong Program Files |
| CUDA toolkit trong Program Files | 12.9, tại `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9` |
| Python để chạy thí nghiệm | 3.12.13, môi trường `.venv-vllm` |
| PyTorch | `2.11.0+cu130` (kèm `torchvision 0.26.0+cu130`, `torchaudio 2.11.0+cu130`) |
| vLLM | `0.20.0+cu132.devnen.2`, bản Windows có file `vllm._C` |
| Các gói đi kèm đã khóa | `xgrammar 0.2.5.post1`, `apache-tvm-ffi 0.1.16`, `flashinfer 0.6.8.post1`, `triton-windows 3.6.0.post26`, `nltk 3.10.4`, `transformers 4.57.6` |
| Công cụ cài gói | `uv 0.12.0` |
| Model đã chạy | `DeepSeek-R1-Distill-Qwen-1.5B` (khoảng 3,3 GB trên GPU, vừa 16 GB) |

`nvidia-smi` in hai số CUDA khác nhau là bình thường:

- Góc trên bên phải, mục **CUDA Version**, là khả năng của driver. Máy này là 13.3.
- Thư mục `CUDA\v12.9` là bộ toolkit cũ cài riêng. PyTorch trong thí nghiệm này dùng CUDA 13 nằm **bên trong** `.venv-vllm`, không dùng toolkit 12.9.

Vì vậy không cài đè CUDA toolkit 13, và không hạ driver. Driver 610.88 đã mới hơn mức tối thiểu của dòng RTX 50 (driver 570 trở lên, để có CUDA 12.8). GPU đã hiện trong `nvidia-smi` là driver đang dùng được.

## Máy khác thì kiểm tra gì

Mở PowerShell và chạy:

```powershell
nvidia-smi
```

Đọc bốn chỗ:

1. Tên card ở bảng dưới. Hướng dẫn này dành cho dòng **RTX 50** (5060, 5070, 5080, 5090), compute capability **12.0**.
2. **Driver Version**. Từ 570.00 trở lên là đủ cho RTX 50. Máy này dùng 610.88.
3. **CUDA Version** ở góc trên. Từ 12.8 trở lên là driver đủ mới. Máy này là 13.3.
4. Bộ nhớ card. Model 1.5B với các tham số ở cuối file này chiếm khoảng 3–4 GB trọng số cộng bộ nhớ đệm. 16 GB chạy được. Card 8 GB chưa được thử với cấu hình này.

Card RTX 30 hoặc RTX 40 là thế hệ khác. File wheel ở bước 3 là bản cho Blackwell (`cu132`, `sm_120`). Có một wheel khác trên cùng trang release ghi chữ Ampere. Wheel Ampere dùng cho card cũ, không dùng cho 5060 Ti.

Mọi file Python (`vllm-deer.py`, `vllm-deer-qwen3.py`, `vanilla_deer.py`, `check.py`) chạy bằng `.venv-vllm` (Python 3.12). Script trong `bashes\` gọi interpreter của thư mục đó.

File `bashes\bash-vllm-deer.sh` là script Linux. Nó chọn GPU số 1 và gọi `python ../vllm-deer.py`. Máy này chỉ có GPU số 0, và `bash` của Windows mở WSL (máy này không có Ubuntu). Chạy trực tiếp lệnh PowerShell ở bước 9.

## Bước 1. Tạo môi trường Python 3.12

Cài [uv](https://docs.astral.sh/uv/) nếu máy chưa có. Kiểm tra:

```powershell
uv --version
```

Máy này in `uv 0.12.0`.

Tạo môi trường ngay trong thư mục DEER:

```powershell
cd "C:\Users\Kiosk AI\Desktop\longpip\deer\DEER"
uv venv .venv-vllm --python 3.12
```

`pyproject.toml` khai báo Python 3.12. Nếu uv in cảnh báo khác, vẫn kiểm tra `python -c "import sys; print(sys.version)"` ra `3.12` trước khi sang bước 2.

Bật môi trường. Dấu nhắc phải đổi thành `(.venv-vllm)`:

```powershell
.\.venv-vllm\Scripts\Activate.ps1
python -c "import sys; print(sys.version)"
```

Dòng in ra phải bắt đầu bằng `3.12`. Máy này là `3.12.13`.

Nếu PowerShell chặn file `Activate.ps1`, chạy một lần trong cửa sổ đó rồi kích hoạt lại:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\.venv-vllm\Scripts\Activate.ps1
```

## Bước 2. Tải wheel vLLM cho Windows

vLLM chính thức không phát hành bản Windows có phần CUDA (`vllm._C`). Bản đang chạy là wheel cộng đồng, đúng Python 3.12 và đúng đời card Blackwell:

[vllm-windows release v0.19.0-devnen.3](https://github.com/devnen/vllm-windows/releases/tag/v0.19.0-devnen.3)

Tên file: `vllm-0.20.0+cu132.devnen.2-cp312-cp312-win_amd64.whl` (khoảng 161 MB).

```powershell
$src = Join-Path $env:TEMP "vllm-0.20.0+cu132.devnen.2-cp312-cp312-win_amd64.whl"
Invoke-WebRequest `
  -Uri "https://github.com/devnen/vllm-windows/releases/download/v0.19.0-devnen.3/vllm-0.20.0%2Bcu132.devnen.2-cp312-cp312-win_amd64.whl" `
  -OutFile $src
(Get-Item $src).Length
```

Kích thước đúng là `168432364`. Số nhỏ hơn nhiều nghĩa là tải chưa xong.

Wheel gốc có file `RECORD` sai định dạng: vài đường dẫn chứa dấu phẩy nên uv từ chối cài. Đoạn sau sửa dấu ngoặc kép cho những dòng đó và ghi ra một wheel mới. Nội dung thư viện không đổi.

```powershell
$src = Join-Path $env:TEMP "vllm-0.20.0+cu132.devnen.2-cp312-cp312-win_amd64.whl"
$dstDir = Join-Path $env:TEMP "vllmfix"
New-Item -ItemType Directory -Force -Path $dstDir | Out-Null
$dst = Join-Path $dstDir "vllm-0.20.0+cu132.devnen.2-cp312-cp312-win_amd64.whl"

.\.venv-vllm\Scripts\python.exe -c @"
import zipfile
from pathlib import Path
src = Path(r'$src')
dst = Path(r'$dst')
if dst.exists():
    dst.unlink()
with zipfile.ZipFile(src, 'r') as zin, zipfile.ZipFile(dst, 'w') as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename.endswith('.dist-info/RECORD'):
            lines = []
            for line in data.decode('utf-8').splitlines():
                if line.count(',') > 2:
                    path, digest, size = line.rsplit(',', 2)
                    path = '"' + path.replace('"', '""') + '"'
                    line = f'{path},{digest},{size}'
                lines.append(line)
            data = ('\n'.join(lines) + '\n').encode('utf-8')
        zout.writestr(item, data)
print(dst, dst.stat().st_size)
"@
```

Giữ nguyên tên file đích, kể cả dấu `+`. Đổi tên thành nhiều dấu `-` sẽ bị uv báo wheel không đủ thành phần tên.

## Bước 3. Cài wheel

Repo có `pyproject.toml` với luật `torch>=2.7`. Nếu cài **không** có `--no-config`, uv bỏ qua phiên bản torch mà wheel yêu cầu và kéo torch khác (đã gặp `2.14` và cả bản CPU `2.15`). Wheel này cần đúng `torch==2.11.0+cu130`.

`--index-strategy unsafe-best-match` để uv lấy được `packaging` mới từ PyPI. Chỉ dùng chỉ mục PyTorch thì bản `packaging` ở đó quá cũ, `flashinfer` không cài được.

```powershell
$wheel = Join-Path $env:TEMP "vllmfix\vllm-0.20.0+cu132.devnen.2-cp312-cp312-win_amd64.whl"
uv pip install --python .venv-vllm --no-config `
  --index-strategy unsafe-best-match `
  --extra-index-url https://download.pytorch.org/whl/cu130 `
  $wheel
```

Bước này tải thêm vài GB (PyTorch CUDA, flashinfer). Chờ đến khi không còn báo lỗi.

Khóa lại ba gói PyTorch, phòng trường hợp bước trên vẫn chọn nhầm bản:

```powershell
uv pip install --python .venv-vllm --no-config --reinstall `
  --index-url https://download.pytorch.org/whl/cu130 `
  "torch==2.11.0+cu130" "torchvision==0.26.0+cu130" "torchaudio==2.11.0+cu130"
```

## Bước 4. Thêm `nltk` và nâng `tvm-ffi`

`vllm-deer.py` cần `nltk`. Wheel không kéo gói này theo.

`xgrammar 0.2.5` đi kèm wheel được biên dịch với `apache-tvm-ffi` mới hơn bản `0.1.9` mà wheel ghi trong phần phụ thuộc. Để bản `0.1.9` thì `xgrammar_bindings.dll` báo thiếu hàm (Windows error 127) ngay khi `import vllm`. Bản đã chạy là `0.1.16`.

```powershell
uv pip install --python .venv-vllm --no-config nltk "apache-tvm-ffi==0.1.16" word2number "latex2sympy2==1.9.1" "antlr4-python3-runtime==4.7.2" "datasets>=3.2,<4" regex "sympy==1.14.0"
```

`datasets` phải nhỏ hơn 4. Bản 5 kéo `huggingface-hub` 2.x, rồi `transformers` 4.57 không import được. `antlr4-python3-runtime` phải là 4.7.2 vì `latex2sympy2` 1.9.1 được sinh bởi ANTLR 4.7. `check.py` và `vanilla_deer.py` dùng chung các gói này trong `.venv-vllm`.

## Bước 5. Kiểm tra GPU và vLLM

```powershell
.\.venv-vllm\Scripts\python.exe -c "import torch; print(torch.__version__); print('cuda', torch.cuda.is_available()); print(torch.cuda.get_device_name(0)); print('arch', torch.cuda.get_device_capability())"
```

Phải thấy đủ bốn ý:

- `2.11.0+cu130`
- `cuda True`
- `NVIDIA GeForce RTX 5060 Ti`
- `arch (12, 0)`

Rồi:

```powershell
.\.venv-vllm\Scripts\python.exe -c "import vllm._C; from vllm import LLM, SamplingParams; import nltk, xgrammar, flashinfer; print('vllm', __import__('vllm').__version__); print('ok')"
```

`flashinfer` chỉ import được sau bước 6. Nếu lệnh này dừng ở `cudart64_13.dll`, làm bước 6 rồi chạy lại lệnh này.

## Bước 6. Trỏ `CUDA_HOME` vào DLL CUDA 13 của PyTorch

`flashinfer` tìm file `cudart64_13.dll` theo thứ tự: `CUDA_HOME`, rồi `CUDA_ROOT`, rồi `CUDA_PATH`. Máy này có `CUDA_PATH` trỏ vào toolkit **12.9**. Torch lại là bản CUDA **13**, nên nó tìm `cudart64_13.dll` trong thư mục 12.9 và không thấy. File đúng nằm ở:

`DEER\.venv-vllm\Lib\site-packages\torch\lib\cudart64_13.dll`

Tạo một thư mục giả có dạng toolkit, và hardlink tới file đó. Không sửa toolkit 12.9 trong Program Files.

```powershell
$root = "C:\Users\Kiosk AI\Desktop\longpip\deer\DEER\.venv-vllm\cuda13-shim"
$bin = Join-Path $root "bin"
New-Item -ItemType Directory -Force -Path $bin | Out-Null
$dll = "C:\Users\Kiosk AI\Desktop\longpip\deer\DEER\.venv-vllm\Lib\site-packages\torch\lib\cudart64_13.dll"
cmd /c mklink /H "$bin\cudart64_13.dll" "$dll"
```

Nếu dòng `mklink` báo file đã tồn tại thì link đã có, bỏ qua.

Mỗi cửa sổ PowerShell mới, trước khi chạy thí nghiệm:

```powershell
$env:CUDA_HOME = "C:\Users\Kiosk AI\Desktop\longpip\deer\DEER\.venv-vllm\cuda13-shim"
$env:CUDA_VISIBLE_DEVICES = "0"
```

`CUDA_HOME` là thư mục `cuda13-shim`, không phải thư mục `bin`. `CUDA_VISIBLE_DEVICES=0` vì máy này có một GPU và script đọc biến này ngay khi khởi động. Thiếu biến này thì script lỗi `KeyError`.

Hai biến này chỉ sống trong cửa sổ hiện tại. Cửa sổ mới thì gán lại. Không ghi đè `CUDA_PATH` của hệ thống.

Chạy lại lệnh import ở cuối bước 5. Dòng cuối phải là `ok`. Có thể kèm `flashinfer 0.6.8.post1`.

## Bước 7. Model và dữ liệu

Model đang dùng nằm tại `DEER\DeepSeek-R1-Distill-Qwen-1.5B`. Kiểm tra:

```powershell
Test-Path ".\DeepSeek-R1-Distill-Qwen-1.5B"
```

`True` thì bỏ qua tải. `False` thì tải bản Hugging Face `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` vào đúng thư mục đó (cần đăng nhập Hugging Face nếu trang yêu cầu):

```powershell
uv pip install --python .venv-vllm --no-config huggingface_hub
.\.venv-vllm\Scripts\huggingface-cli.exe download deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --local-dir ".\DeepSeek-R1-Distill-Qwen-1.5B"
```

1.5B vừa bộ nhớ 16 GB. Bản 14B ở script gốc nặng khoảng 28 GB, không nằm trong 16 GB. Bản 7B ở dạng bfloat16 cũng chật trên card này.

Dữ liệu đã có sẵn trong `data\`. GSM8K là `data\gsm8k\test.jsonl`, 1319 câu. Các bộ khác cùng kiểu thư mục: `math`, `aime`, `aime25`, `amc`, `gpqa`, `olympiadbench`.

## Bước 8. Một chỗ đã sửa trong `vllm-deer.py`

File trên máy này đã có `enforce_eager=True` khi tạo engine. Lần chạy `--batch_size 8` xử lý được khoảng 127/1319 câu, rồi kernel Triton dừng (`libtriton.pyd` gọi `abort`, sau đó hiện `cudaErrorLaunchFailure`) lúc một câu dài khoảng 9700 token. Log engine lúc đó là `enforce_eager=False` và `cudagraph_mode=FULL_AND_PIECEWISE`. Dòng `enforce_eager=True` tắt CUDA graph, là cách xử lý đã gắn vào script sau lỗi đó. Lần chạy sau chậm hơn một chút. Coi là xong chỉ khi terminal in `Evaluation completed!`

Nếu bạn lấy lại file gốc từ GitHub, đoạn tạo `LLM(...)` cần có dòng `enforce_eager=True`:

```python
llm_engine = LLM(
    model=args.model_name_or_path,
    tensor_parallel_size=len(available_gpus),
    dtype=args.dtype,
    max_model_len=args.max_len + 8000,
    gpu_memory_utilization=args.gpu_memory_utilization,
    trust_remote_code=True,
    enforce_eager=True,
)
```

`batch_size` mặc định trong script là 2000. Với GSM8K, một lần gọi sẽ đưa cả 1319 câu vào GPU. vLLM khi đó xếp khoảng 256 câu cùng lúc và card 16 GB lỗi `cudaErrorLaunchFailure` ngay từ câu đầu. Lệnh chạy bên dưới đặt `--batch_size 8`.

## Bước 9. Chạy

Trong cửa sổ đã bật `(.venv-vllm)`, gán lại hai biến môi trường rồi chạy. Lần đầu engine biên dịch kernel, có thể im vài phút. Chờ đến dòng `vLLM LLM engine initialized successfully.`

```powershell
cd "C:\Users\Kiosk AI\Desktop\longpip\deer\DEER"
.\.venv-vllm\Scripts\Activate.ps1
$env:CUDA_HOME = "C:\Users\Kiosk AI\Desktop\longpip\deer\DEER\.venv-vllm\cuda13-shim"
$env:CUDA_VISIBLE_DEVICES = "0"
python .\vllm-deer.py `
  --model_name_or_path ".\DeepSeek-R1-Distill-Qwen-1.5B" `
  --dataset_dir ".\data" `
  --output_path ".\outputs" `
  --dataset gsm8k `
  --threshold 0.9 `
  --think_ratio 0.6 `
  --max_generated_tokens 16000 `
  --policy avg1 `
  --batch_size 8
```

Script tự gọi `vllm.LLM(...)` trong cùng tiến trình. Không cần mở `vllm serve` hay server riêng.

Ý các tham số của lệnh này:

| Tham số | Giá trị | Ý nghĩa |
| --- | --- | --- |
| `--dataset gsm8k` | gsm8k | Đọc `data\gsm8k\test.jsonl` |
| `--threshold 0.9` | 0.95 là mặc định của script | Độ tin cậy của câu trả lời thử. Vượt ngưỡng thì dừng suy nghĩ và chốt đáp án |
| `--think_ratio 0.6` | với DeepSeek-R1-Distill | Phần ngân sách token dành cho đoạn suy nghĩ. `0.6 * 16000 = 9600` token |
| `--policy avg1` | trung bình cộng | Cách tính độ tin cậy cho họ DeepSeek-R1-Distill. Model Qwen3 dùng script `vllm-deer-qwen3.py` và `avg2` |
| `--max_generated_tokens 16000` | | Trần token cho một câu. Script cộng thêm 8000 khi cấp bộ nhớ cho vLLM, nên context tối đa là 24000 |
| `--batch_size 8` | mặc định script là 2000 | Số câu gửi vào một lần `generate`. Giữ 8 trên card 16 GB này |
| `--points` | mặc định `1` | `1` thì điểm ngắt suy nghĩ là từ `Wait`. `0` thì dùng `Alternatively` |

Trong lúc chạy, các dòng sau là đúng hướng:

- `Successfully loaded dataset: .\data/gsm8k/test.jsonl, total 1319 questions`
- `Test generation successful.` Một câu thử rất ngắn. Đây chưa phải kết quả thí nghiệm.
- `Question N: Reached early exit threshold` hoặc `Early exit threshold not reached ... Appending 'Wait'`
- Thanh `Processing questions` tăng dần, ví dụ `114/1319`

Ba dòng này mới là chạy xong:

```text
Evaluation completed! Attempted to process 1319 questions in total, ...
Results saved to: .\outputs\DeepSeek-R1-Distill-Qwen-1.5B\gsm8k\<mã-lần-chạy>\results.jsonl
```

Cùng thư mục có `metadata.json`. Lần GSM8K đã chạy xong trước thay đổi này vẫn nằm ở file `greedy_p0.9_....jsonl` cũ, không có metadata.

Mỗi `n` câu xong (`n` mặc định bằng `batch_size`, với `vanilla_deer.py` thì `n` là 1) được nối vào `results.jsonl`. Tham số của lần chạy nằm ở `metadata.json` cùng thư mục. Chạy lại mà model, dataset, threshold và các tham số sinh câu giống hệt thì script nối tiếp file đó và bỏ qua các `index` đã có. Lệch một tham số thì tạo thư mục mới. `batch_size` chỉ đổi số câu mỗi lần ghi, không tạo lần chạy mới.

Vài dòng cảnh báo có thể xuất hiện và lần chạy trước vẫn đi tiếp được: socket gloo lỗi `10049`, `NIXL is not available`, `Not enough SMs to use max_autotune_gemm mode`.

## Các file Python khác

Cùng một cửa sổ đã bật `(.venv-vllm)`. `vanilla_deer.py` cũng dùng GPU, nên gán hai biến môi trường như bước 9. `check.py` chỉ chấm file jsonl, không cần GPU.

`vllm-deer-stage1.py` chạy cùng cấu hình GSM8K với bước 9, và bật answer forcing hai giai đoạn. Khi bài làm chưa có `\boxed{...}`, script giữ lại `af_reserve_tokens` token rồi sinh thêm tối đa `af_max_tokens` token bên trong `\boxed{}`. Kết quả nằm ở `outputs\DeepSeek-R1-Distill-Qwen-1.5B\gsm8k\<mã-lần-chạy>\results.jsonl`, khác thư mục của `vllm-deer.py` vì tên script và các cờ `af` khác nhau.

```powershell
python .\vllm-deer-stage1.py `
  --model_name_or_path ".\DeepSeek-R1-Distill-Qwen-1.5B" `
  --dataset_dir ".\data" `
  --output_path ".\outputs" `
  --dataset gsm8k `
  --threshold 0.9 `
  --think_ratio 0.6 `
  --max_generated_tokens 16000 `
  --policy avg1 `
  --batch_size 8 `
  --af 1 `
  --af_reserve_tokens 64 `
  --af_max_tokens 32

python .\vllm-deer-qwen3.py `
  --model_name_or_path ".\Qwen3-4B" `
  --dataset_dir ".\data" `
  --output_path ".\outputs" `
  --dataset math `
  --threshold 0.95 `
  --think_ratio 0.8 `
  --max_generated_tokens 16000 `
  --policy avg2 `
  --batch_size 8

python .\vanilla_deer.py `
  --model_name_or_path ".\DeepSeek-R1-Distill-Qwen-1.5B" `
  --dataset math `
  --threshold 0.95 `
  --max_len 16384

python .\check.py `
  --model_name_or_path ".\DeepSeek-R1-Distill-Qwen-1.5B" `
  --data_name gsm8k `
  --generation_path ".\outputs\DeepSeek-R1-Distill-Qwen-1.5B\gsm8k\greedy_p0.9_ratio0.6_len16000_temperature0.0_run_time1_no_thinking0_rep0_points1_policyavg1.jsonl"
```

Qwen3-4B trong lệnh đầu chỉ là ví dụ. Thư mục model phải có trên đĩa trước khi chạy. `check.py` chạy sau khi file jsonl đã được ghi.

## Khi gặp lại các lỗi đã xử lý

| Bạn thấy | Việc cần làm |
| --- | --- |
| `No module named 'vllm._C'` | Chưa cài wheel ở bước 3, hoặc cửa sổ chưa bật `.venv-vllm`. Dấu nhắc phải là `(.venv-vllm)` và `python -c "import sys; print(sys.version)"` phải in `3.12` |
| `No module named 'nltk'` | Chạy lại lệnh `uv pip install ... nltk` ở bước 4 |
| `xgrammar_bindings.dll` không load, hoặc Windows error 127 | Cài `apache-tvm-ffi==0.1.16` như bước 4, rồi mở cửa sổ PowerShell mới |
| `FileNotFoundError` ... `cudart64_13.dll` trong thư mục `CUDA\v12.9` | Làm bước 6 và gán `$env:CUDA_HOME` trong cửa sổ hiện tại |
| `KeyError: 'CUDA_VISIBLE_DEVICES'` | Gán `$env:CUDA_VISIBLE_DEVICES = "0"` |
| `cudaErrorLaunchFailure`, `EngineDeadError`, hoặc `Exception Code: 0x80000003` ngay khi mới chạy | Thêm `--batch_size 8`. Batch mặc định 2000 làm GPU lỗi lập tức |
| Cùng lỗi CUDA đó sau khi đã xử lý được hơn 100 câu, stack có `libtriton.pyd` | Kiểm tra `vllm-deer.py` còn `enforce_eager=True` (bước 8) |
| `torch` in ra `2.4.0+cpu`, hoặc `+cu130` nhưng không phải `2.11.0` | Chạy lại lệnh khóa torch ở bước 3. Nhớ `--no-config` |
| uv báo wheel sai `RECORD` hoặc sai số thành phần tên file | Làm lại bước 2. Tên file giữ dấu `+` và đúng 6 phần ngăn bởi `-` |
| Thanh tiến độ đứng ở `0/1319` rồi process thoát | Chưa thành công. Đọc bảng này theo dòng lỗi cuối, chưa có file jsonl |

Sau khi sửa một lỗi cài đặt, đóng hẳn cửa sổ PowerShell cũ. GPU vẫn bị tiến trình chết giữ thì khởi động lại máy trước lần chạy mới.
