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
