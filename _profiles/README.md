# 음성 엔진 서버별 소스

기본 엔진 폴더는 기존 통합 소스를 유지한다. 서버별 소스는 `_profiles/wsl-gpu`와 `_profiles/ysna-cpu`에서 관리한다. 두 프로필은 별도 서버용이며 공통 컨테이너 이름이나 포트를 사용하므로 한 호스트에서 동시에 실행하지 않는다.

| 프로필 | 출처 | 엔진과 포트 |
| --- | --- | --- |
| `wsl-gpu` | WSL-server `a3bff3f` 및 작업 트리 | Whisper GPU 8101, KoMix v2 8108, CosyVoice 8203 |
| `ysna-cpu` | ysna-server `56a5f8f` 및 작업 트리 | Whisper 8101, Moonshine 8102, Zipformer 8105, SenseVoice 8106, Whisper Turbo 8107, Supertonic 8201, MeloTTS 8202, XTTS 8204, Qwen3-TTS 8205, MOSS-TTS-Nano 8207, WeSpeaker 8301, CAM++ 8302 |

목록 조회는 `VOICE_PROFILE=wsl-gpu bash voicectl.sh list` 또는 `VOICE_PROFILE=ysna-cpu bash voicectl.sh list`로 실행한다. `VOICE_PROFILE` 미지정 시 기존 루트 엔진 목록을 사용한다. WSL 프로필은 `docker-compose`, ysna 프로필은 `docker compose`를 사용한다. 프로필은 기존 서버를 재현하기 위한 목록이므로 새 엔진 생성은 루트에서만 지원한다.

## 별도 준비가 필요한 빌드 입력

- WSL CosyVoice의 `cosyvoice/repo/`는 기존 서버의 upstream 커밋 `074ca6d`와 Matcha-TTS 서브모듈 `dd9105b`를 사용한다. 기존 루트의 ROCm용 벤더 복사본과 동일하다고 가정하지 않는다.
- ysna MOSS-TTS-Nano의 `moss-tts-nano/repo/`는 기존 서버 upstream 커밋 `cc7bdf1`을 사용한다.
- ysna XTTS와 MOSS-TTS-Nano의 `voices/`는 사용 권한을 확인한 참조 음원으로 별도 준비한다. KoMix v2 모델은 해당 엔진의 `models/`에 별도로 준비하고, WSL Whisper GPU 이미지를 먼저 빌드해야 한다.
- 운영 환경 파일과 Docker 공유 네트워크 `proxy-network`는 각 대상 환경에서 관리한다.

## 로컬 검증

2026-12-07 · 어울 · 서버 전용 엔진 추가 및 기존 엔진 설정 반영. 서버에서 읽은 허용 목록 소스 79개를 SHA-256으로 대조했다. 최초 검증에서 Windows 기본 인코딩과 Bash 실행 제한을 확인했고, UTF-8 지정과 허용된 Git Bash 실행으로 검증했다. 기존 서버의 Whisper Turbo 메타데이터 `ENGINE_NAME=whisper-turbo-turbo`는 원본대로 보존했다. 엔진 선택 키는 폴더명 `whisper-turbo`다. `edge-tts/`는 확인된 엔진 목록과 소스 반영 대상에서 제외했다.

Python과 PyYAML, Bash로 `python -B -m unittest discover -s tests -v`를 실행한다. Windows에서 필요하면 환경 변수 `VOICE_TEST_BASH`에 Git Bash 경로를 지정한다. 엔진 목록, Compose YAML 및 포트·기기 설정, 소스 문법과 로컬 빌드 입력 참조에 대한 테스트 5건을 통과했다. Docker Compose CLI 검사, 이미지 빌드, 실제 엔진 기동과 추론은 별도 검증 사항이다. CRLF는 LF로 정규화했고, 스트리밍 모듈과 XTTS Dockerfile의 파일 끝 빈 줄을 정리했다.

다음 조치는 필요한 별도 빌드 입력을 확보한 뒤, 승인받은 환경에서 빌드와 기동을 검증하는 것이다.

### 2026-12-07 · 어울 · 로컬 Docker 검증

Windows PC의 로컬 Ubuntu WSL에서 Docker 소켓 `unix:///var/run/docker.sock`을 확인했다. 엔진 설정을 읽기 전용으로 검사하고, 빌드는 작업 전용 `voice-local-qa-80fa8cf-*` 태그로 실행한다. 검증 이미지는 ID 확인 후 해당 태그만 제거한다. 공용 빌드 캐시나 다른 태그는 유지한다.

- Compose v5.1.1의 `config --quiet`로 15/15 통과. JSON 렌더에서 WSL 8101/8108/8203 및 NVIDIA 예약, ysna CAM++ 8302·Qwen3 8205·XTTS 8204 및 CPU 설정을 확인했다.
- 로컬 `linux/amd64` 이미지 빌드 성공 5종: Whisper GPU `96767d6517d6`, KoMix v2 `03349dd3c8e1`, Whisper CPU `74977ba6fb56`, Zipformer `dce2fc3f789b`, Supertonic `a05dfcc89b5c`. KoMix 빌드는 기존 로컬 `voice-whisper-gpu:latest`를 사용했다.
- 빌드 시간 제한 5종: WeSpeaker, Moonshine, SenseVoice, Qwen3-TTS, MeloTTS. CAM++·Whisper Turbo 2종은 로컬 WSL 호출 시간 초과로 Docker 빌드 진입을 확인하지 못했다. Qwen3-TTS는 CPU 실행 설정이지만 로컬 amd64 의존성 설치에서 NVIDIA CUDA 패키지를 내려받기 시작했다.
- 빌드 입력 누락 3종: CosyVoice 벤더 소스, MOSS 벤더 소스 및 참조 음원, XTTS 참조 음원. KoMix 모델은 실행 시 마운트 대상이며 이미지 빌드 성공과 별개다.
- 검증용 이미지 5개의 ID와 라벨을 대조해 태그를 제거하고 잔류 태그 0개를 확인했다. 기존 `voice-whisper-gpu:latest`의 이미지 ID는 전후 동일했다.
- 다음 검증: 누락 입력 준비, 시간 제한이 걸린 빌드 재실행, ysna arm64 이미지 및 실제 엔진 동작 검증. 대상 서버에서의 검증은 별도 승인 후 진행한다.

### 2026-12-07 · 어울 · 로컬 빌드 재검증

공개 벤더 소스는 프로필의 Git 제외 경로인 `repo/`에 고정 커밋으로 준비한다. 음성 합성 빌드에 한해 임시 `voices/default.wav`에 합성 무음 WAV를 넣어 파일 복사와 패키징을 확인한다. 이 WAV는 검증 후 제거한다. 로컬 Ubuntu WSL의 검증 전용 `voice-local-qa-3e6052c-*` 이미지 태그는 검증 후 ID·라벨을 확인해 제거한다.

- 어울. CosyVoice `074ca6d`, Matcha-TTS `dd9105b`, MOSS `cc7bdf1` 체크아웃 확인. CosyVoice의 심볼릭 링크 8개는 Windows Git 설정에 따라 일반 파일로 체크아웃되어 Linux 링크 동작은 미검증이다. 합성 무음 WAV는 제거했으며 실제 참조 음원은 별도 준비 대상이다.
- 재시도 성공 6종: WeSpeaker `bca1b9b87d3e`, Moonshine `79fcdfbcc27c`, Whisper Turbo `13a972bf662e`, CAM++ `c5a7bd6cf074`, SenseVoice `4f04b06f28f3`, MeloTTS `5b2cd0fd8387`. 누적 linux/amd64 이미지 확인 11/15.
- 480초 제한으로 최종 이미지 미확인 4종: CosyVoice, MOSS, XTTS, Qwen3-TTS. MOSS와 Qwen3는 CPU 실행 설정을 유지했으나 amd64 설치 중 CUDA 패키지가 내려왔다. 첫 TTS 묶음 호출에서 WSL 타임아웃 1회 후 재시도로 실행했다.
- Compose CLI 15/15, 로컬 테스트 5/5 통과. Dockerfile·Compose·엔진 환경 설정 변경 없음. arm64 빌드, 모델 로딩 및 실제 추론은 미검증이다.

### 2026-12-07 · 어울 · 남은 4종 장시간 빌드

로컬 Ubuntu WSL에서 `voice-local-qa-fc3cf70-*` 태그로 검증한다. CosyVoice는 WSL 임시 디렉터리에서 Git에 저장된 심볼릭 링크를 복원한다. MOSS와 XTTS의 임시 무음 WAV, WSL 임시 디렉터리, 검증 이미지 태그는 결과 확인 뒤 제거한다.

- 25분 한도 로컬 linux/amd64 빌드 4/4 성공: CosyVoice `8a652bf4af40`, MOSS `4860933513ad`, XTTS `ab9796071634`, Qwen3-TTS `524a135f3400`. 누적 15/15. MOSS·XTTS는 합성 무음 입력으로 빌드만 검증했다.
- CosyVoice의 WSL 빌드 입력 8개는 실제 심볼릭 링크다. 최초 이미지 내부 검사 1회가 비정상 종료한 뒤, Git 추적 링크 8개의 링크 값과 대상의 존재 여부를 이미지 안에서 개별 대조해 8/8 통과했다.
- 엔진 환경 설정·Compose·Dockerfile 변경 없음. 서버 적용, arm64 빌드, 모델 로딩과 추론은 미검증이다.
