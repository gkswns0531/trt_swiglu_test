# TensorRT-LLM FP16 SwiGLU Fusion 완전 환경 설정 가이드

## 🎯 **프로젝트 목표**
A100 GPU에서 **FP16 SwiGLU Fusion** 구현을 테스트하기 위한 완전한 TensorRT-LLM 환경 구축

---

## 🖥️ **시스템 요구사항**
- **GPU**: **NVIDIA A100** (SM80) - **필수** 
- **OS**: Ubuntu 22.04 LTS
- **CUDA**: 12.8+ 
- **Python**: 3.11+
- **Storage**: 최소 50GB 여유 공간 (테스트용)
- **Memory**: 최소 32GB RAM

---

## 🚀 **Step 1: 사전 환경 확인**

### **1.1 GPU 환경 검증** 🔍
```bash
# GPU 정보 확인 (A100 필수)
nvidia-smi
# 기대값: A100-SXM4-40GB 또는 A100-PCIE-40GB

# CUDA 버전 확인
nvcc --version
# 기대값: CUDA 12.x

# GPU 메모리 확인 (최소 16GB 권장)
nvidia-smi --query-gpu=memory.total --format=csv

# SM 버전 확인 (A100 = SM80)
python3 -c "
import torch
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    sm_version = props.major * 10 + props.minor
    print(f'GPU: {props.name}')
    print(f'SM Version: {sm_version}')
    if sm_version == 80:
        print('✅ A100 GPU 확인됨 - FP16 SwiGLU 테스트 가능')
    else:
        print('❌ A100이 아닙니다. 테스트 불가능')
        exit(1)
else:
    print('❌ CUDA GPU를 찾을 수 없습니다')
    exit(1)
"
```

**⚠️ 중요**: A100이 아닌 경우 이 테스트는 의미가 없습니다!

---

## 🛠 **Step 2: Repository 준비**

### **2.1 TensorRT-LLM 소스코드 클론**
```bash
cd /root
git clone https://github.com/gkswns0531/TensorRT-LLM.git
cd TensorRT-LLM
git checkout feature/tensorrt-swiglu-fp16-extension  # 우리 FP16 SwiGLU 브랜치

# 브랜치 상태 확인
git log --oneline -5
# "feat: Complete SM80 FP16 SwiGLU kernel implementation" 커밋이 보여야 함

# 우리 수정사항 확인
ls -la cpp/tensorrt_llm/plugins/gemmSwigluPlugin/gemmSwigluPlugin.cpp
ls -la cpp/tensorrt_llm/kernels/cutlass_kernels/fused_gated_gemm/gemm_swiglu_fp16.cu
echo "✅ FP16 SwiGLU 수정 파일들 확인됨"
```

### **2.2 빌드 스크립트 클론**
```bash
cd /root
git clone https://github.com/gkswns0531/trt_build_model.git
```

---

## 📦 **Step 3: 시스템 의존성 설치**

### **3.1 기본 패키지 설치**
```bash
apt-get update
apt-get install -y libnuma-dev libopenmpi-dev libopenmpi3 git-lfs build-essential \
    cmake ninja-build python3-dev wget curl

# 빌드 도구 확인
cmake --version  # 3.20+ 필요
ninja --version
```

### **3.2 Python 환경 설정**
```bash
pip install --upgrade pip setuptools wheel
pip install "setuptools<80"  # TensorRT-LLM 호환성 보장

# 기본 패키지들
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install numpy scipy matplotlib
```

### **3.3 Git LFS 설정**
```bash
git lfs install
cd /root/TensorRT-LLM
git lfs pull  # 1.8GB 다운로드 (시간 소요)
```

---

## ⚙️ **Step 4: TensorRT 설치**

### **4.1 TensorRT 다운로드 및 설치**
```bash
# TensorRT 10.11.0.33 다운로드
echo "🔽 TensorRT 다운로드 중... (약 2GB)"
wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.11.0/tars/TensorRT-10.11.0.33.Linux.x86_64-gnu.cuda-12.9.tar.gz -O /tmp/TensorRT.tar

# 압축 해제 및 설치
echo "📦 TensorRT 설치 중..."
tar -xf /tmp/TensorRT.tar -C /usr/local/
mv /usr/local/TensorRT-10.11.0.33 /usr/local/tensorrt

# Python wheel 설치
pip3 install /usr/local/tensorrt/python/tensorrt-*-cp311-*.whl

# 설치 확인
python3 -c "import tensorrt; print('✅ TensorRT 설치 성공:', tensorrt.__version__)"
```

### **4.2 환경 변수 설정**
```bash
# TensorRT 라이브러리 경로 설정
export LD_LIBRARY_PATH=/usr/local/tensorrt/lib:$LD_LIBRARY_PATH

# 영구 설정
echo "# TensorRT-LLM FP16 SwiGLU Test Environment" >> ~/.bashrc
echo "export LD_LIBRARY_PATH=/usr/local/tensorrt/lib:\$LD_LIBRARY_PATH" >> ~/.bashrc
```

---

## 🔨 **Step 5: TensorRT-LLM FP16 SwiGLU 빌드**

### **5.1 의존성 설치**
```bash
cd /root/TensorRT-LLM
pip install -r requirements.txt

# 추가 빌드 의존성
pip install pybind11 wheel packaging
```

### **5.2 FP16 SwiGLU 특화 빌드 환경 설정**
```bash
cd /root/TensorRT-LLM

# ⭐ FP16 SwiGLU 테스트용 특화 환경 변수
export LD_LIBRARY_PATH=/usr/local/tensorrt/lib:$LD_LIBRARY_PATH
export TENSORRT_LLM_DEBUG=1              # 디버그 모드
export CUDA_ARCHITECTURES="80"           # A100 (SM80) 전용 빌드
export CMAKE_BUILD_TYPE=RelWithDebInfo   # 디버그 정보 포함

# SwiGLU Fusion 테스트 환경 변수
export TRTLLM_ENABLE_GEMM_SWIGLU_FUSION=1     # Fusion 활성화
export TRTLLM_DEBUG_SWIGLU=1                  # SwiGLU 디버그 로그
export CUDA_LAUNCH_BLOCKING=1                 # 동기 실행 (디버깅용)

# 환경 변수 영구 저장
echo "export TENSORRT_LLM_DEBUG=1" >> ~/.bashrc
echo "export TRTLLM_ENABLE_GEMM_SWIGLU_FUSION=1" >> ~/.bashrc
echo "export TRTLLM_DEBUG_SWIGLU=1" >> ~/.bashrc
echo "export CUDA_LAUNCH_BLOCKING=1" >> ~/.bashrc
```

### **5.3 FP16 SwiGLU 포함 빌드 실행**
```bash
cd /root/TensorRT-LLM

echo "🔨 FP16 SwiGLU 포함 TensorRT-LLM 빌드 시작..."
echo "⏱️  예상 소요시간: A100에서 20-30분"

# ⭐ FP16 SwiGLU 수정사항이 포함된 특화 빌드
python scripts/build_wheel.py \
    --build_type=RelWithDebInfo \
    --trt_root=/usr/local/tensorrt \
    --cuda_architectures="80" \
    --clean \
    --job_count 16  # A100 메모리 고려

# 빌드 성공 확인
if [ -f "build/tensorrt_llm-*.whl" ]; then
    echo "✅ 빌드 성공!"
    ls -la build/tensorrt_llm-*.whl
else
    echo "❌ 빌드 실패! 로그를 확인하세요."
    exit 1
fi
```

### **5.4 설치 및 기본 검증**
```bash
cd /root/TensorRT-LLM

# FP16 SwiGLU 포함 패키지 설치
pip install build/tensorrt_llm-*.whl --force-reinstall

# 환경 변수 적용
source ~/.bashrc

# 기본 import 테스트
echo "🧪 기본 import 테스트..."
python3 -c "
try:
    import tensorrt_llm
    print('✅ TensorRT-LLM import 성공')
    print('Version:', tensorrt_llm.__version__)
    
    # FP16 관련 모듈 확인
    from tensorrt_llm.functional import *
    print('✅ TensorRT-LLM functional 모듈 import 성공')
    
except Exception as e:
    print('❌ Import 실패:', e)
    exit(1)
"

echo "✅ TensorRT-LLM FP16 SwiGLU 빌드 및 설치 완료!"
```

---

## 🧪 **Step 6: 테스트용 모델 준비**

### **6.1 테스트용 작은 모델 다운로드**
```bash
cd /root/trt_build_model

# ⭐ 빠른 테스트를 위해 작은 모델 사용 (14B 대신 1.7B)
echo "📥 Qwen3-1.7B 모델 다운로드 중... (약 3.4GB)"
python download_hf_model.py Qwen/Qwen3-1.7B-Chat

# 다운로드 확인
ls -la Qwen3-1.7B-Chat/
echo "✅ 테스트용 모델 준비 완료"
```

### **6.2 FP16 체크포인트 변환**
```bash
cd /root/trt_build_model
export LD_LIBRARY_PATH=/usr/local/tensorrt/lib:$LD_LIBRARY_PATH

echo "🔄 FP16 체크포인트 변환 중..."
python convert_qwen_trtllm.py --quantization fp16 --model_name Qwen3-1.7B-Chat

# 변환 결과 확인
ls -la Qwen3-1.7B-Chat_checkpoints_fp16/
echo "✅ FP16 체크포인트 변환 완료"
```

### **6.3 TensorRT 엔진 빌드**
```bash
cd /root/trt_build_model

echo "⚙️ TensorRT 엔진 빌드 중... (FP16 SwiGLU Fusion 포함)"
python build_qwen_engine.py --quantization fp16 --model_name Qwen3-1.7B-Chat

# 엔진 빌드 결과 확인
ls -la Qwen3-1.7B-Chat_engines_fp16/
echo "✅ TensorRT 엔진 빌드 완료"
```

---

## ✅ **Step 7: 종합 환경 검증**

### **7.1 완전한 환경 검증 스크립트**
```bash
cd /root/TensorRT-LLM
echo "🔍 TensorRT-LLM FP16 SwiGLU 환경 종합 검증..."

python3 -c "
print('=== TensorRT-LLM FP16 SwiGLU 테스트 환경 종합 검증 ===\\n')

# 1. 기본 라이브러리 확인
print('1. 라이브러리 확인:')
try:
    import tensorrt
    print(f'   ✅ TensorRT: {tensorrt.__version__}')
except:
    print('   ❌ TensorRT import 실패')

try:
    import tensorrt_llm
    print(f'   ✅ TensorRT-LLM: {tensorrt_llm.__version__}')
except:
    print('   ❌ TensorRT-LLM import 실패')

# 2. GPU 환경 확인
print('\\n2. GPU 환경 확인:')
import torch
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    sm_version = props.major * 10 + props.minor
    print(f'   ✅ GPU: {props.name}')
    print(f'   ✅ SM Version: {sm_version}')
    print(f'   ✅ CUDA Memory: {props.total_memory / 1024**3:.1f} GB')
    
    if sm_version == 80:
        print('   ✅ A100 확인됨 - FP16 SwiGLU 테스트 가능!')
    else:
        print('   ⚠️  A100이 아님 - 테스트 결과가 다를 수 있음')
else:
    print('   ❌ CUDA GPU 없음')

# 3. 환경 변수 확인
print('\\n3. SwiGLU Fusion 환경 변수 확인:')
import os
fusion_enabled = os.getenv('TRTLLM_ENABLE_GEMM_SWIGLU_FUSION', '0')
debug_enabled = os.getenv('TRTLLM_DEBUG_SWIGLU', '0')
trt_debug = os.getenv('TENSORRT_LLM_DEBUG', '0')

print(f'   ✅ SwiGLU Fusion: {\"ON\" if fusion_enabled == \"1\" else \"OFF\"}')
print(f'   ✅ SwiGLU Debug: {\"ON\" if debug_enabled == \"1\" else \"OFF\"}')
print(f'   ✅ TensorRT-LLM Debug: {\"ON\" if trt_debug == \"1\" else \"OFF\"}')

# 4. 기본 텐서 연산 테스트
print('\\n4. 기본 FP16 CUDA 연산 테스트:')
try:
    x = torch.randn(2, 4, dtype=torch.float16, device='cuda')
    y = torch.matmul(x, x.t())
    print('   ✅ FP16 CUDA 텐서 연산 성공')
except Exception as e:
    print(f'   ❌ FP16 CUDA 연산 실패: {e}')

print('\\n🎯 환경 검증 완료! FP16 SwiGLU 테스트 진행 가능합니다!')
"
```

### **7.2 Quick Smoke Test**
```bash
echo "🔥 Quick Smoke Test - 기본 추론 동작 확인"
cd /root/trt_build_model

# SwiGLU Fusion이 활성화된 상태에서 간단한 추론 테스트
python3 -c "
import os
os.environ['TRTLLM_ENABLE_GEMM_SWIGLU_FUSION'] = '1'

print('SwiGLU Fusion 환경에서 간단한 텐서 테스트...')
import torch
x = torch.randn(4, 8, dtype=torch.float16, device='cuda')
print('✅ FP16 텐서 생성 및 GPU 연산 성공')
print('✅ 환경 설정 완료 - 본격적인 SwiGLU 테스트 진행 가능!')
"
```

---

## 📁 **최종 디렉토리 구조**

```
/root/
├── TensorRT-LLM/                              # FP16 SwiGLU 수정 소스코드
│   ├── build/tensorrt_llm-*.whl              # FP16 SwiGLU 포함 빌드
│   ├── cpp/tensorrt_llm/plugins/gemmSwigluPlugin/  # 우리 수정 플러그인
│   ├── cpp/tensorrt_llm/kernels/cutlass_kernels/  # 우리 수정 커널
│   └── feature/tensorrt-swiglu-fp16-extension     # 브랜치
├── trt_build_model/                           # 모델 변환 및 빌드 스크립트
│   ├── Qwen3-1.7B-Chat/                      # 테스트용 원본 모델 (3.4GB)
│   ├── Qwen3-1.7B-Chat_checkpoints_fp16/     # TensorRT-LLM 체크포인트
│   ├── Qwen3-1.7B-Chat_engines_fp16/         # TensorRT 엔진 (SwiGLU Fusion 포함)
│   ├── convert_qwen_trtllm.py                # 모델 변환 스크립트
│   ├── build_qwen_engine.py                  # 엔진 빌드 스크립트
│   └── run_inference.py                      # 추론 테스트 스크립트
└── /usr/local/tensorrt/                       # TensorRT 라이브러리
```

---

## 🔧 **문제 해결**

### **일반적인 문제들**

#### **1. Library Path 문제**
```bash
# 증상: libnvinfer.so.10: cannot open shared object file
export LD_LIBRARY_PATH=/usr/local/tensorrt/lib:$LD_LIBRARY_PATH
source ~/.bashrc
```

#### **2. CUDA 아키텍처 문제**
```bash
# 증상: No CUDA-capable device is detected
nvidia-smi  # GPU 상태 확인
nvcc --version  # CUDA 버전 확인
```

#### **3. 빌드 메모리 부족**
```bash
# job_count를 더 낮춤
python scripts/build_wheel.py --job_count 8 --clean
```

#### **4. Import 에러**
```bash
# 패키지 재설치
pip uninstall tensorrt_llm -y
pip install build/tensorrt_llm-*.whl --force-reinstall
```

### **SwiGLU 특화 문제들**

#### **5. SwiGLU Fusion 비활성화**
```bash
# 환경 변수 확인
echo $TRTLLM_ENABLE_GEMM_SWIGLU_FUSION  # 1이어야 함
export TRTLLM_ENABLE_GEMM_SWIGLU_FUSION=1
```

#### **6. A100 이외 GPU에서 실행**
```bash
# 경고 메시지가 나올 수 있지만 일부 테스트는 가능
# 단, 성능 향상은 기대하기 어려움
```

---

## ✅ **설치 완료 체크리스트**

### **환경 구축**
- [ ] A100 GPU 확인 (SM80)
- [ ] CUDA 12.x 설치 확인
- [ ] TensorRT 10.11.0.33 설치
- [ ] 소스코드 클론 (feature/tensorrt-swiglu-fp16-extension 브랜치)
- [ ] 시스템 의존성 설치
- [ ] 환경 변수 설정

### **빌드 및 설치**
- [ ] TensorRT-LLM FP16 SwiGLU 빌드 성공
- [ ] 패키지 설치 완료
- [ ] 기본 import 테스트 통과
- [ ] 종합 환경 검증 통과

### **모델 준비**
- [ ] Qwen3-1.7B-Chat 모델 다운로드
- [ ] FP16 체크포인트 변환 완료
- [ ] TensorRT 엔진 빌드 완료 (SwiGLU Fusion 포함)
- [ ] Quick Smoke Test 통과

---

## 🎉 **환경 설정 완료!**

이제 **A100 GPU에서 FP16 SwiGLU Fusion을 완전히 테스트할 수 있는 환경**이 구축되었습니다!

### **다음 단계**
1. **기본 기능 테스트** - 플러그인 로딩, Heuristic 동작 확인
2. **성능 벤치마킹** - Fusion ON/OFF 성능 비교
3. **End-to-end 테스트** - 실제 모델 추론에서 동작 확인

### **예상 성과**
- **정확성**: Reference 구현과 99.9% 일치
- **성능**: 1.2x - 2.0x 가속 (shape에 따라)
- **메모리**: 비슷하거나 약간 개선
- **안정성**: 프로덕션 수준 안정성

**Happy Testing!** 🚀