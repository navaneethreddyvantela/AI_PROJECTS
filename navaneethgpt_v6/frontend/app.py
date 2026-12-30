from __future__ import annotations

import base64
import binascii
import codecs
import json
import os
import re
from pathlib import Path
from urllib.parse import unquote_plus

import requests
import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=False)
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000/api/v1").rstrip("/")

st.set_page_config(page_title="NavaneethGPT v6.0", page_icon="⌨️", layout="wide")


def api_call(method: str, path: str, *, payload=None, token: str | None = None, timeout: int = 60):
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        response = requests.request(
            method,
            f"{API_BASE_URL}{path}",
            json=payload,
            headers=headers,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise RuntimeError(
            "Cannot reach the FastAPI backend. Start the backend in a separate terminal first. "
            f"Details: {exc}"
        ) from exc
    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"API error {response.status_code}: {detail}")
    if response.status_code == 204 or not response.content:
        return None
    content_type = response.headers.get("content-type", "")
    return response.json() if "application/json" in content_type else response.content


def local_decode(text: str, operation: str) -> str:
    if operation == "Base64 decode":
        compact = re.sub(r"\s+", "", text)
        compact += "=" * ((4 - len(compact) % 4) % 4)
        try:
            return base64.b64decode(compact, validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError) as exc:
            raise ValueError("Input is not valid UTF-8 Base64 text.") from exc
    if operation == "Hexadecimal decode":
        compact = re.sub(r"\s+", "", text)
        try:
            return bytes.fromhex(compact).decode("utf-8")
        except (ValueError, UnicodeDecodeError) as exc:
            raise ValueError("Input is not valid UTF-8 hexadecimal text.") from exc
    if operation == "URL decode":
        return unquote_plus(text)
    if operation == "ROT13 transform":
        return codecs.decode(text, "rot_13")
    if operation in ("QWERTY: key typed one position left", "QWERTY: key typed one position right"):
        direction = -1 if operation.endswith("left") else 1
        rows = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
        mapping = {}
        for row in rows:
            for index, char in enumerate(row):
                target = index + direction
                if 0 <= target < len(row):
                    mapping[char] = row[target]
                    mapping[char.upper()] = row[target].upper()
        return "".join(mapping.get(char, char) for char in text)
    raise ValueError("Select a supported transformation.")


def caesar_shift(text: str, shift: int) -> str:
    output = []
    for char in text:
        if "a" <= char <= "z":
            output.append(chr((ord(char) - 97 + shift) % 26 + 97))
        elif "A" <= char <= "Z":
            output.append(chr((ord(char) - 65 + shift) % 26 + 65))
        else:
            output.append(char)
    return "".join(output)


def save_local_result(token: str, kind: str, original: str, result: str):
    return api_call(
        "POST",
        "/history",
        payload={"analysis_type": kind, "input_text": original, "result_text": result},
        token=token,
    )


def auth_screen():
    st.title("⌨️ NavaneethGPT v6.0")
    st.caption("FastAPI backend · Streamlit frontend · SQLite · Groq")
    st.info("Create a local account or sign in. Your password is handled by the backend; the frontend does not store it.")
    login_tab, register_tab = st.tabs(["Sign in", "Create account"])
    with login_tab:
        with st.form("login_form"):
            username = st.text_input("Username", max_chars=24)
            password = st.text_input("Password", type="password", max_chars=256)
            submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)
        if submitted:
            try:
                data = api_call("POST", "/auth/login", payload={"username": username, "password": password})
                st.session_state.access_token = data["access_token"]
                st.session_state.user = data["user"]
                st.rerun()
            except RuntimeError as exc:
                st.error(str(exc))
    with register_tab:
        with st.form("register_form"):
            new_username = st.text_input("Choose a username", max_chars=24)
            new_password = st.text_input("Create a password (at least 8 characters)", type="password", max_chars=256)
            confirm = st.text_input("Confirm password", type="password", max_chars=256)
            submitted = st.form_submit_button("Create account", type="primary", use_container_width=True)
        if submitted:
            if new_password != confirm:
                st.error("The passwords do not match.")
            else:
                try:
                    result = api_call("POST", "/auth/register", payload={"username": new_username, "password": new_password})
                    st.success(result["message"])
                except RuntimeError as exc:
                    st.error(str(exc))


if "access_token" not in st.session_state:
    st.session_state.access_token = ""
if "user" not in st.session_state:
    st.session_state.user = None

token = st.session_state.access_token
if not token:
    auth_screen()
    st.stop()

try:
    current_user = api_call("GET", "/auth/me", token=token)
    st.session_state.user = current_user
except RuntimeError as exc:
    st.session_state.access_token = ""
    st.session_state.user = None
    st.warning(f"Your session needs to be refreshed. {exc}")
    auth_screen()
    st.stop()

with st.sidebar:
    st.title("⚙️ Workspace")
    st.caption("NavaneethGPT v6.0")
    st.success(f"Signed in as {current_user['username']}")
    st.caption(f"API: {API_BASE_URL}")
    if st.button("Sign out", use_container_width=True):
        try:
            api_call("POST", "/auth/logout", token=token)
        except RuntimeError:
            pass
        st.session_state.access_token = ""
        st.session_state.user = None
        st.rerun()
    st.divider()
    try:
        health = api_call("GET", "/health")
        st.caption(f"Backend: {health['status']} · Model: {health['model']}")
        if not health["groq_configured"]:
            st.warning("Groq key is not configured on the backend.")
    except RuntimeError as exc:
        st.error(str(exc))

st.title("⌨️ NavaneethGPT v6.0")
st.caption("A separate frontend and API backend for your keyboard-text analyzer")
st.info("Random keysmashes cannot be genuinely translated without a known code, cipher, keyboard mapping, or labelled training data. Real decoders below perform only the named deterministic transformation.")

ai_tab, decoder_tab, patterns_tab, history_tab = st.tabs(
    ["🧠 AI Analyzer", "🧪 Decoder Lab", "⌨️ Pattern Explorer", "🗂️ History & Export"]
)

with ai_tab:
    st.subheader("Ask the AI to analyze keyboard text")
    ai_input = st.text_area("Input text", height=140, max_chars=4000, key="ai_input")
    playful = st.checkbox("Include a clearly labelled funny fictional guess", value=True)
    if st.button("Analyze with AI", type="primary", use_container_width=True):
        if not ai_input.strip():
            st.warning("Enter some text first.")
        else:
            with st.spinner("The FastAPI backend is requesting an analysis from Groq..."):
                try:
                    result = api_call(
                        "POST", "/analyze",
                        payload={"input_text": ai_input.strip(), "playful_guess": playful},
                        token=token,
                        timeout=75,
                    )
                    st.success("Analysis completed and saved to your account history.")
                    st.markdown(result["result_text"])
                except RuntimeError as exc:
                    st.error(str(exc))

with decoder_tab:
    st.subheader("Deterministic decoding and transformations")
    decoder_input = st.text_area("Text to transform", height=120, key="decoder_input")
    operation = st.selectbox(
        "Choose a transformation",
        ["Base64 decode", "Hexadecimal decode", "URL decode", "ROT13 transform", "QWERTY: key typed one position left", "QWERTY: key typed one position right"],
    )
    if st.button("Run transformation", type="primary"):
        if not decoder_input:
            st.warning("Enter text first.")
        else:
            try:
                decoded = local_decode(decoder_input, operation)
                st.code(decoded)
                save_local_result(token, operation, decoder_input, decoded)
                st.success("Transformation saved to your history.")
            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))
    st.divider()
    st.markdown("#### Caesar cipher explorer")
    caesar_input = st.text_input("Text for Caesar shifts", key="caesar_input")
    if st.button("Show all 25 shifts"):
        if not caesar_input:
            st.warning("Enter text first.")
        else:
            rows = [{"shift": shift, "output": caesar_shift(caesar_input, shift)} for shift in range(1, 26)]
            st.dataframe(rows, use_container_width=True, hide_index=True)
            try:
                save_local_result(token, "Caesar shifts", caesar_input, json.dumps(rows, ensure_ascii=False))
                st.success("Caesar results saved to your history.")
            except RuntimeError as exc:
                st.error(str(exc))

with patterns_tab:
    st.subheader("Local pattern analysis")
    pattern_input = st.text_area("Enter text", height=130, key="pattern_input")
    if st.button("Inspect patterns", type="primary"):
        if not pattern_input.strip():
            st.warning("Enter text first.")
        else:
            try:
                response = api_call(
                    "POST", "/patterns",
                    payload={"input_text": pattern_input.strip(), "playful_guess": False},
                    token=token,
                )
                report = response["report"]
                st.success("Pattern report generated and saved.")
                a, b, c, d = st.columns(4)
                a.metric("Characters", report["characters"])
                b.metric("Letters", report["letters"])
                c.metric("Digits", report["digits"])
                d.metric("Symbols", report["symbols"])
                st.write(f"**Classification:** {report['classification']}")
                st.json(report)
            except RuntimeError as exc:
                st.error(str(exc))

with history_tab:
    st.subheader("Your saved analysis history")
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        limit = st.selectbox("Records", [20, 50, 100, 200], index=1)
    with col2:
        refresh = st.button("Refresh history")
    with col3:
        st.caption("History is stored by the FastAPI backend in SQLite and filtered by your account.")
    try:
        history = api_call("GET", f"/history?limit={limit}", token=token)
        if not history:
            st.info("No saved analyses yet. Use AI Analyzer, Decoder Lab, or Pattern Explorer first.")
        else:
            st.write(f"Showing {len(history)} record(s).")
            st.download_button(
                "Download JSON",
                data=json.dumps(history, ensure_ascii=False, indent=2),
                file_name="navaneethgpt_history.json",
                mime="application/json",
            )
            csv_lines = ["id,created_at,analysis_type,input_text,result_text"]
            import csv as csv_module
            from io import StringIO
            buffer = StringIO()
            writer = csv_module.DictWriter(buffer, fieldnames=["id", "created_at", "analysis_type", "input_text", "result_text"])
            writer.writeheader()
            writer.writerows(history)
            st.download_button("Download CSV", data=buffer.getvalue().encode("utf-8-sig"), file_name="navaneethgpt_history.csv", mime="text/csv")
            for item in history:
                with st.expander(f"#{item['id']} · {item['analysis_type']} · {item['created_at']}"):
                    st.markdown("**Input**")
                    st.code(item["input_text"])
                    st.markdown("**Result**")
                    st.text(item["result_text"])
                    if st.button("Delete this record", key=f"delete_{item['id']}"):
                        try:
                            api_call("DELETE", f"/history/{item['id']}", token=token)
                            st.success("Record deleted. Refresh the page to update the list.")
                            st.rerun()
                        except RuntimeError as exc:
                            st.error(str(exc))
            with st.expander("Danger zone: clear all my history"):
                confirm_clear = st.checkbox("I understand this permanently deletes my saved analyses", key="confirm_clear")
                if st.button("Delete all my history", disabled=not confirm_clear):
                    try:
                        message = api_call("DELETE", "/history", token=token)
                        st.success(message["message"])
                        st.rerun()
                    except RuntimeError as exc:
                        st.error(str(exc))
    except RuntimeError as exc:
        st.error(str(exc))

st.divider()
st.caption("NavaneethGPT v6.0 · Streamlit UI communicates with FastAPI over HTTP. Keep the backend .env file private.")
