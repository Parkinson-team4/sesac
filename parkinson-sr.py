#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import asyncio
import os
import speech_recognition as sr
import json
import aiohttp
from aiohttp import FormData
import pyttsx3
from dotenv import load_dotenv
import schedule
import threading
import time
from datetime import datetime, timedelta
import re
import pvporcupine
import pyaudio
import struct
import logging
import tempfile
import traceback

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("saesak")
load_dotenv()

# 환경변수 확인 (필요 시 기본값 사용)
AZURE_FUNCTION_URL = os.getenv("AZURE_FUNCTION_URL")
DEVICE_ID = os.getenv("DEVICE_ID", "default-device")
PORCUPINE_ACCESS_KEY = os.getenv("PORCUPINE_ACCESS_KEY")
PARKINSON_FUNCTION_URL = os.getenv("PARKINSON_FUNCTION_URL")
PARKINSON_FUNCTION_KEY = os.getenv("PARKINSON_FUNCTION_KEY")

print("🔍 Azure Function URL:", AZURE_FUNCTION_URL)
print("🔍 DEVICE_ID:", DEVICE_ID)
print("🔍 Porcupine Access Key:", "설정됨" if PORCUPINE_ACCESS_KEY else "❌ 설정 필요")
print("🔍 Parkinson Function URL:", PARKINSON_FUNCTION_URL)
print(
    "🔍 Parkinson Function Key:", "설정됨" if PARKINSON_FUNCTION_KEY else "❌ 설정 필요"
)

# 예약 정보 저장용 전역 변수
scheduled_jobs = []
scheduler_running = False


def speak_text(text):
    """TTS 설정 최적화 (동기)"""
    try:
        print(f"🔊 새싹아: {text}")
        tts_engine = pyttsx3.init()
        # 음성/속도 설정 (환경에 따라 다름)
        voices = tts_engine.getProperty("voices")
        if voices:
            for voice in voices:
                name = voice.name.lower()
                if "korean" in name or "yang" in name or "female" in name:
                    try:
                        tts_engine.setProperty("voice", voice.id)
                        break
                    except Exception:
                        continue
        tts_engine.setProperty("rate", 180)
        tts_engine.setProperty("volume", 0.9)
        tts_engine.say(text)
        tts_engine.runAndWait()
    except Exception as e:
        logger.error(f"❌ TTS 오류: {e}")


def analyze_parkinson_sync(audio_data):
    """동기 방식으로 파킨슨 분석 실행 (별도 스레드용)"""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(analyze_parkinson_from_wav(audio_data))
    finally:
        loop.close()


class PorcupineWakeWordDetector:
    """Porcupine 웨이크 워드 감지기 - 한국어 커스텀 키워드"""

    def __init__(self, access_key, keyword_path=None):
        self.access_key = access_key
        self.keyword_path = keyword_path or "ko_windows.ppn"
        self.porcupine = None
        self.pa = None
        self.audio_stream = None

    def initialize(self):
        try:
            if not os.path.exists(self.keyword_path):
                logger.error(f"❌ 키워드 파일을 찾을 수 없습니다: {self.keyword_path}")
                return False

            self.porcupine = pvporcupine.create(
                access_key=self.access_key,
                keyword_paths=[self.keyword_path],
                model_path="porcupine_params_ko.pv",
                sensitivities=[0.8],
            )
            self.pa = pyaudio.PyAudio()
            self.audio_stream = self.pa.open(
                rate=self.porcupine.sample_rate,
                channels=1,
                format=pyaudio.paInt16,
                input=True,
                frames_per_buffer=self.porcupine.frame_length,
            )
            logger.info("✅ Porcupine 초기화 완료")
            logger.info(
                f"   샘플레이트: {self.porcupine.sample_rate}Hz, 프레임길이: {self.porcupine.frame_length}"
            )
            return True
        except Exception as e:
            logger.error(f"❌ Porcupine 초기화 실패: {e}")
            logger.debug(traceback.format_exc())
            return False

    def listen_for_wake_word(self, timeout=None):
        if not self.porcupine or not self.audio_stream:
            logger.error("❌ Porcupine가 초기화되지 않았습니다.")
            return False

        logger.info("🎤 한국어 웨이크 워드 감지 중... ('새싹아'라고 말해보세요)")
        start_time = time.time()
        try:
            while True:
                if timeout and (time.time() - start_time) > timeout:
                    return False
                pcm = self.audio_stream.read(
                    self.porcupine.frame_length, exception_on_overflow=False
                )
                pcm = struct.unpack_from("h" * self.porcupine.frame_length, pcm)
                keyword_index = self.porcupine.process(pcm)
                if keyword_index >= 0:
                    logger.info("✅ 한국어 웨이크 워드 감지됨! (새싹아)")
                    return True
        except Exception as e:
            logger.error(f"❌ 웨이크 워드 감지 오류: {e}")
            logger.debug(traceback.format_exc())
            return False

    def cleanup(self):
        try:
            if self.audio_stream:
                self.audio_stream.close()
            if self.pa:
                self.pa.terminate()
            if self.porcupine:
                self.porcupine.delete()
            logger.info("✅ Porcupine 리소스 정리 완료")
        except Exception as e:
            logger.error(f"❌ Porcupine 정리 오류: {e}")


def setup_speech_recognizer():
    recognizer = sr.Recognizer()
    try:
        microphone = sr.Microphone()
        with microphone as source:
            logger.info("🔧 음성 인식기 캘리브레이션 중...")
            recognizer.adjust_for_ambient_noise(source, duration=1)
        recognizer.energy_threshold = 300
        recognizer.dynamic_energy_threshold = True
        recognizer.pause_threshold = 0.8
        logger.info("✅ 음성 인식기 설정 완료")
        return recognizer, microphone
    except Exception as e:
        logger.error(f"❌ 음성 인식기 설정 오류: {e}")
        return None, None


def recognize_speech_improved(recognizer, microphone, timeout=10, phrase_limit=5):
    """개선된 음성 인식: (텍스트, AudioData) 반환"""
    try:
        logger.info("🎤 명령어 음성 입력 대기 중...")
        with microphone as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.3)
            logger.info(f"✅ 명령어를 말씀해 주세요 (최대 {phrase_limit}초)")
            audio = recognizer.listen(
                source, timeout=timeout, phrase_time_limit=phrase_limit
            )
        logger.info("🔄 음성 인식 중...")
        languages_to_try = ["ko-KR", "en-US"]
        for lang in languages_to_try:
            try:
                text = recognizer.recognize_google(audio, language=lang)
                logger.info(f"✅ 인식 성공 ({lang}): '{text}'")
                return text, audio
            except sr.UnknownValueError:
                continue
            except sr.RequestError as e:
                logger.error(f"❌ {lang} API 오류: {e}")
                continue
        logger.warning("❌ 모든 언어로 음성 인식 실패")
        return None, audio
    except sr.WaitTimeoutError:
        logger.warning(f"❌ {timeout}초 동안 음성이 감지되지 않았습니다.")
        return None, None
    except Exception as e:
        logger.error(f"❌ 음성 인식 오류: {e}")
        logger.debug(traceback.format_exc())
        return None, None


async def send_command_to_azure_function(command):
    """조명 제어용 Azure Function으로 요청 전송 (기존 로직 재사용)"""
    try:
        function_url = AZURE_FUNCTION_URL
        if not function_url:
            raise ValueError("AZURE_FUNCTION_URL 환경 변수가 설정되지 않았습니다.")
        payload = {
            "command": command,
            "deviceId": DEVICE_ID,
            "timestamp": time.time(),
        }
        logger.info(f"🌐 Azure Function으로 요청 전송: {function_url}")
        logger.info(f"📄 요청 데이터: {json.dumps(payload, ensure_ascii=False)}")
        async with aiohttp.ClientSession() as session:
            async with session.post(
                function_url,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=aiohttp.ClientTimeout(total=10),
            ) as response:
                status_code = response.status
                response_text = await response.text()
                logger.info(f"📊 응답 상태 코드: {status_code}")
                logger.info(f"📨 응답 내용: {response_text}")
                if status_code == 200:
                    try:
                        response_json = json.loads(response_text)
                        if response_json.get("success"):
                            logger.info("✅ IoT Hub 메시지 전송 완료!")
                        else:
                            logger.warning(
                                f"❌ IoT Hub 전송 실패: {response_json.get('error', '알 수 없는 오류')}"
                            )
                    except json.JSONDecodeError:
                        logger.info("✅ 응답을 텍스트로 받았습니다.")
                else:
                    logger.error(
                        f"❌ Azure Function 요청 실패 (상태 코드: {status_code})"
                    )
    except aiohttp.ClientTimeout:
        logger.error("❌ Azure Function 요청 시간 초과 (10초)")
    except aiohttp.ClientError as e:
        logger.error(f"❌ HTTP 요청 오류: {e}")
    except Exception as e:
        logger.error(f"❌ Azure Function 요청 오류: {e}")
        logger.debug(traceback.format_exc())


async def analyze_parkinson_from_wav(audio_data: sr.AudioData):
    """파킨슨병 분석: wav로 저장 후 Azure Function으로 전송"""
    temp_filename = None
    try:
        # 임시 wav 파일로 저장
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmpf:
            temp_filename = tmpf.name
            wav_bytes = audio_data.get_wav_data()
            tmpf.write(wav_bytes)
        logger.info(f"💾 녹음 파일 저장 완료: {temp_filename}")

        # 파일 크기 확인
        file_size = os.path.getsize(temp_filename)
        logger.info(f"📏 파일 크기: {file_size} bytes")

        # FormData 준비 및 전송
        data = FormData()
        with open(temp_filename, "rb") as file_obj:
            data.add_field(
                "file", file_obj, filename="audio.wav", content_type="audio/wav"
            )
            headers = {
                "x-functions-key": PARKINSON_FUNCTION_KEY,
                "User-Agent": "SaesakVoiceControl/1.0",
            }

            logger.info(f"🌐 파킨슨 분석 요청 전송: {PARKINSON_FUNCTION_URL}")
            logger.info(
                f"🔑 Function Key 길이: {len(PARKINSON_FUNCTION_KEY) if PARKINSON_FUNCTION_KEY else 0}"
            )

            async with aiohttp.ClientSession() as session:
                try:
                    async with session.post(
                        PARKINSON_FUNCTION_URL,
                        data=data,
                        headers=headers,
                        timeout=aiohttp.ClientTimeout(total=30),
                    ) as response:
                        status_code = response.status
                        response_text = await response.text()

                        logger.info(f"🧠 파킨슨병 분석 응답 상태: {status_code}")
                        logger.info(f"🧠 응답 헤더: {dict(response.headers)}")
                        logger.info(f"🧠 응답 내용 전체: {response_text}")

                        if status_code == 200:
                            try:
                                result = json.loads(response_text)
                                diagnosis = result.get("result", "unknown")
                                confidence = result.get("confidence", {})

                                logger.info(f"🧠 진단 결과: {diagnosis}")
                                if confidence:
                                    logger.info(
                                        f"🧠 신뢰도 - 건강: {confidence.get('healthy', 0):.2%}, "
                                        f"파킨슨: {confidence.get('parkinson', 0):.2%}"
                                    )

                                # 파킨슨으로 판단되면 TTS로 권고
                                if (
                                    isinstance(diagnosis, str)
                                    and diagnosis.lower() == "parkinson"
                                ):
                                    logger.info(
                                        "🔔 파킨슨 가능성 감지 → 사용자에게 안내합니다."
                                    )
                                    speak_text(
                                        "목소리 분석 결과, 파킨슨병 가능성이 있습니다. 병원에서 진료를 받아보시길 권고드립니다."
                                    )
                                else:
                                    logger.info("🧠 파킨슨 미확인 결과(정상 가능)")
                                    speak_text("목소리 분석이 완료되었습니다.")

                            except json.JSONDecodeError as e:
                                logger.error(f"❌ JSON 파싱 오류: {e}")
                                logger.error(f"❌ 원본 응답: {response_text}")
                        else:
                            logger.error(f"❌ HTTP 에러 {status_code}: {response_text}")

                # ⭐ 중요: 이 부분만 수정! (기존 코드의 except 구문들)
                except asyncio.TimeoutError:  # aiohttp.ClientTimeout 대신 사용
                    logger.error("❌ 파킨슨 분석 요청 시간 초과 (30초)")
                except aiohttp.ClientConnectorError as e:
                    logger.error(f"❌ 연결 오류: {e}")
                except aiohttp.ClientError as e:
                    logger.error(f"❌ HTTP 클라이언트 오류: {e}")

    except Exception as e:
        logger.error(f"❌ 파킨슨병 분석 전체 오류: {e}")
        logger.error(f"❌ 오류 상세: {traceback.format_exc()}")
    finally:
        # 임시파일 삭제
        try:
            if temp_filename and os.path.exists(temp_filename):
                os.remove(temp_filename)
                logger.debug(f"🧹 임시파일 삭제: {temp_filename}")
        except Exception as e:
            logger.error(f"❌ 임시파일 삭제 오류: {e}")


def execute_scheduled_command(command, job_id):
    """예약된 명령어 실행"""
    logger.info(f"⏰ 예약된 명령어 실행: {command}")
    if command == "turn on the light":
        speak_text("예약된 시간이 되었습니다. 조명을 켜겠습니다.")
    elif command == "turn off the light":
        speak_text("예약된 시간이 되었습니다. 조명을 끄겠습니다.")
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(send_command_to_azure_function(command))
    finally:
        loop.close()
    global scheduled_jobs
    scheduled_jobs = [job for job in scheduled_jobs if job["id"] != job_id]
    logger.info(f"✅ 예약 작업 완료 및 제거 (ID: {job_id})")


def parse_time_expression(text):
    """시간 표현을 파싱하여 실행 시간 계산"""
    original_text = text
    text = text.replace(" ", "")
    date_offset = 0
    date_keywords = {
        "오늘": 0,
        "내일": 1,
        "모레": 2,
        "다음날": 1,
        "tomorrow": 1,
        "today": 0,
    }
    for keyword, offset in date_keywords.items():
        if keyword in original_text.lower():
            date_offset = offset
            break
    minute_pattern = r"(\d+)분[후뒤]"
    minute_match = re.search(minute_pattern, text)
    if minute_match:
        minutes = int(minute_match.group(1))
        target_time = datetime.now() + timedelta(minutes=minutes)
        return target_time, f"{minutes}분 후"
    hour_pattern = r"(\d+)시간[후뒤]"
    hour_match = re.search(hour_pattern, text)
    if hour_match:
        hours = int(hour_match.group(1))
        target_time = datetime.now() + timedelta(hours=hours)
        return target_time, f"{hours}시간 후"
    second_pattern = r"(\d+)초[후뒤]"
    second_match = re.search(second_pattern, text)
    if second_match:
        seconds = int(second_match.group(1))
        target_time = datetime.now() + timedelta(seconds=seconds)
        return target_time, f"{seconds}초 후"
    time_patterns = [
        (
            r"오후(\d+)시(\d+)분",
            lambda h, m: (int(h) + 12 if int(h) != 12 else 12, int(m)),
        ),
        (
            r"저녁(\d+)시(\d+)분",
            lambda h, m: (int(h) + 12 if int(h) < 12 else int(h), int(m)),
        ),
        (
            r"밤(\d+)시(\d+)분",
            lambda h, m: (int(h) + 12 if int(h) < 12 else int(h), int(m)),
        ),
        (r"오전(\d+)시(\d+)분", lambda h, m: (int(h) if int(h) != 12 else 0, int(m))),
        (r"새벽(\d+)시(\d+)분", lambda h, m: (int(h), int(m))),
        (r"(\d+)시(\d+)분", lambda h, m: (int(h), int(m))),
        (r"오후(\d+)시", lambda h: (int(h) + 12 if int(h) != 12 else 12, 0)),
        (r"저녁(\d+)시", lambda h: (int(h) + 12 if int(h) < 12 else int(h), 0)),
        (r"밤(\d+)시", lambda h: (int(h) + 12 if int(h) < 12 else int(h), 0)),
        (r"오전(\d+)시", lambda h: (int(h) if int(h) != 12 else 0, 0)),
        (r"새벽(\d+)시", lambda h: (int(h), 0)),
        (r"(\d+)시", lambda h: (int(h), 0)),
    ]
    for pattern, conv in time_patterns:
        match = re.search(pattern, text)
        if match:
            groups = match.groups()
            if len(groups) == 2:
                hour, minute = conv(groups[0], groups[1])
            else:
                hour, minute = conv(groups[0])
            now = datetime.now()
            target_time = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            if date_offset > 0:
                target_time += timedelta(days=date_offset)
                time_desc = f"{'내일' if date_offset == 1 else '모레'} {target_time.strftime('%H:%M')}"
            else:
                if target_time <= now:
                    target_time += timedelta(days=1)
                    time_desc = f"내일 {target_time.strftime('%H:%M')}"
                else:
                    time_desc = f"오늘 {target_time.strftime('%H:%M')}"
            return target_time, time_desc
    return None, None


def analyze_command_with_schedule(text):
    """명령어 분석 (예약 기능 포함)"""
    if not text:
        return None, None, None
    text_lower = text.lower()
    logger.info(f"🔍 명령어 분석 중: '{text}'")
    cancel_keywords = ["취소", "삭제", "없애", "그만", "cancel", "stop"]
    schedule_keywords = ["예약", "스케줄", "schedule"]
    if any(k in text_lower for k in cancel_keywords) and any(
        k in text_lower for k in schedule_keywords
    ):
        return "cancel_schedule", None, None
    check_keywords = ["확인", "보기", "알려줘", "뭐가", "어떤", "list", "show"]
    if any(k in text_lower for k in check_keywords) and any(
        k in text_lower for k in schedule_keywords
    ):
        return "check_schedule", None, None
    target_time, time_desc = parse_time_expression(text)
    turn_on_keywords = ["켜", "키", "on", "온", "점등", "불켜", "라이트켜"]
    turn_off_keywords = ["꺼", "끄", "off", "오프", "소등", "불꺼", "라이트꺼"]
    light_keywords = ["불", "라이트", "light", "조명", "전등", "등", "램프"]
    has_light_keyword = any(k in text_lower for k in light_keywords)
    has_turn_on = any(k in text_lower for k in turn_on_keywords)
    has_turn_off = any(k in text_lower for k in turn_off_keywords)
    logger.info(
        f"  조명 키워드: {has_light_keyword}, 켜기: {has_turn_on}, 끄기: {has_turn_off}"
    )
    command = None
    if has_turn_on and not has_turn_off:
        command = "turn on the light"
    elif has_turn_off and not has_turn_on:
        command = "turn off the light"
    elif has_light_keyword and has_turn_on:
        command = "turn on the light"
    elif has_light_keyword and has_turn_off:
        command = "turn off the light"
    elif has_light_keyword and not has_turn_off:
        command = "turn on the light"
    logger.info(f"  최종 명령: {command}")
    return command, target_time, time_desc


def add_scheduled_job(command, target_time, time_desc):
    job_id = f"job_{int(time.time())}"
    now = datetime.now()
    if target_time <= now + timedelta(minutes=1):
        delay_seconds = (target_time - now).total_seconds()
        if delay_seconds > 0:

            def delayed_execution():
                time.sleep(delay_seconds)
                execute_scheduled_command(command, job_id)

            thread = threading.Thread(target=delayed_execution, daemon=True)
            thread.start()
            job_info = {
                "id": job_id,
                "command": command,
                "time": target_time.strftime("%Y-%m-%d %H:%M:%S"),
                "description": time_desc,
                "job_object": None,
            }
            scheduled_jobs.append(job_info)
        else:
            speak_text("죄송합니다. 이미 지난 시간입니다.")
            return
    else:
        job = (
            schedule.every()
            .day.at(target_time.strftime("%H:%M"))
            .do(execute_scheduled_command, command, job_id)
            .tag(job_id)
        )
        job_info = {
            "id": job_id,
            "command": command,
            "time": target_time.strftime("%Y-%m-%d %H:%M"),
            "description": time_desc,
            "job_object": job,
        }
        scheduled_jobs.append(job_info)
    action = "조명을 켜는" if command == "turn on the light" else "조명을 끄는"
    speak_text(f"네, {time_desc}에 {action} 작업을 예약하겠습니다.")
    logger.info(
        f"✅ 예약 등록: {action} 작업 - {target_time.strftime('%Y-%m-%d %H:%M:%S')}"
    )


def cancel_all_schedules():
    global scheduled_jobs
    if not scheduled_jobs:
        speak_text("현재 취소할 예약이 없습니다.")
        return
    for job_info in scheduled_jobs:
        if job_info["job_object"]:
            schedule.cancel_job(job_info["job_object"])
    count = len(scheduled_jobs)
    scheduled_jobs = []
    speak_text(f"네, 총 {count}개의 예약을 모두 취소했습니다.")
    logger.info(f"✅ {count}개 예약 취소 완료")


def show_schedules():
    if not scheduled_jobs:
        speak_text("현재 예약된 작업이 없습니다.")
        return
    speak_text(f"현재 {len(scheduled_jobs)}개의 예약이 있습니다.")
    logger.info("\n📅 현재 예약 목록:")
    for i, job_info in enumerate(scheduled_jobs, 1):
        action = (
            "조명 켜기" if job_info["command"] == "turn on the light" else "조명 끄기"
        )
        logger.info(f"  {i}. {action} - {job_info['time']}")
        if i == 1:
            speak_text(
                f"첫 번째로 {job_info['description']}에 {action} 예약이 있습니다."
            )


def run_scheduler():
    global scheduler_running
    scheduler_running = True
    logger.info("📅 스케줄러 시작됨")
    while scheduler_running:
        schedule.run_pending()
        time.sleep(1)


async def main():
    print("🎯 새싹아 음성 제어 시스템 시작 (한국어 웨이크 워드 감지)")
    if not PORCUPINE_ACCESS_KEY:
        print("❌ PORCUPINE_ACCESS_KEY 환경 변수가 설정되지 않았습니다.")
        return
    wake_detector = PorcupineWakeWordDetector(
        access_key=PORCUPINE_ACCESS_KEY, keyword_path="ko_windows.ppn"
    )
    if not wake_detector.initialize():
        print("❌ Porcupine 초기화 실패")
        return
    recognizer, microphone = setup_speech_recognizer()
    if not recognizer or not microphone:
        print("❌ 음성 인식기 초기화 실패")
        wake_detector.cleanup()
        return
    scheduler_thread = threading.Thread(target=run_scheduler, daemon=True)
    scheduler_thread.start()
    print("🎙️ '새싹아' 이라고 말해주세요 → 조명 명령 또는 예약 대기")
    try:
        while True:
            print(f"\n📣 웨이크 워드 대기 중... (현재 예약: {len(scheduled_jobs)}개)")
            if wake_detector.listen_for_wake_word():
                speak_text("네, 무엇을 도와드릴까요?")
                print("\n💡 명령을 말해주세요! (즉시/예약/관리)")
                for attempt in range(3):
                    print(f"\n🗣️ 명령 인식 시도 {attempt + 1}/3")
                    recognized_text, audio_data = recognize_speech_improved(
                        recognizer, microphone, timeout=15, phrase_limit=8
                    )
                    # 병렬로 파킨슨 분석 시작 (음성 파일이 있으면)
                    # if audio_data:
                    #     # 백그라운드로 분석 (실패해도 메인 흐름 영향 없음)
                    #     asyncio.create_task(analyze_parkinson_from_wav(audio_data))

                    # 새 코드:
                    if audio_data:
                        # 별도 스레드에서 파킨슨 분석 실행 (웨이크워드 감지 방해 안함)
                        thread = threading.Thread(
                            target=analyze_parkinson_sync,
                            args=(audio_data,),
                            daemon=True,
                        )
                        thread.start()

                    if recognized_text:
                        command, target_time, time_desc = analyze_command_with_schedule(
                            recognized_text
                        )
                        if command == "cancel_schedule":
                            cancel_all_schedules()
                            break
                        elif command == "check_schedule":
                            show_schedules()
                            break
                        elif command and target_time:
                            add_scheduled_job(command, target_time, time_desc)
                            break
                        elif command:
                            if command == "turn on the light":
                                speak_text("네, 조명을 켜겠습니다.")
                            elif command == "turn off the light":
                                speak_text("네, 조명을 끄겠습니다.")
                            action_text = (
                                "조명 켜기"
                                if command == "turn on the light"
                                else "조명 끄기"
                            )
                            logger.info(f"✅ {action_text} 명령이 인식되었습니다!")
                            await send_command_to_azure_function(command)
                            break
                        else:
                            speak_text(
                                "죄송합니다. 명령을 이해하지 못했습니다. 다시 말씀해 주세요."
                            )
                            logger.warning(
                                f"❌ 인식할 수 없는 명령입니다. 인식된 텍스트: '{recognized_text}'"
                            )
                    else:
                        speak_text("음성을 인식하지 못했습니다. 다시 말씀해 주세요.")
                        logger.warning("❌ 음성 인식 실패. 다시 시도해주세요.")
                    if attempt < 2:
                        await asyncio.sleep(1)
                else:
                    speak_text(
                        "죄송합니다. 명령을 인식하지 못했습니다. 다시 웨이크 워드를 말해주세요."
                    )
                    logger.warning("❌ 3번 시도 후에도 명령을 인식하지 못했습니다.")
                print("\n🔄 명령 처리 완료. 웨이크 워드를 기다립니다...")
                await asyncio.sleep(1)
            await asyncio.sleep(0.1)
    except KeyboardInterrupt:
        print("\n👋 프로그램을 종료합니다.")
    finally:
        wake_detector.cleanup()
        global scheduler_running
        scheduler_running = False


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n👋 프로그램을 종료합니다.")
        scheduler_running = False
