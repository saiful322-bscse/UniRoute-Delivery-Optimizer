import hashlib
import os
import random
import sqlite3
from datetime import datetime, timedelta
from typing import Any, Dict, List

import folium
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from algorithms import (
    build_distance_matrix,
    compare_algorithms,
    run_priority_aware_tsp,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
PERSIST_DIR = os.path.join(os.path.expanduser("~"), ".uniroute")
os.makedirs(PERSIST_DIR, exist_ok=True)
DB_PATH = os.path.join(PERSIST_DIR, "uniroute.db")
DATA_CSV = os.path.join(APP_DIR, "data", "dhaka_locations.csv")
MANAGER_CODE = "UNIROUTE-MANAGER-2026"

ALGO_COLORS = {
    "Nearest Neighbor": "blue",
    "Hill Climbing (2-opt)": "green",
    "Simulated Annealing": "red",
    "Genetic Algorithm (OX)": "purple",
}

PRIORITY_LABELS = {
    "P0": "Medicine · P0 (8h · Preempts)",
    "P1": "Commercial · P1 (24h Standard)",
    "P2": "Raw Material · P2 (48–72h Fill-in)",
}

st.set_page_config(
    page_title="UniRoute Delivery Optimizer",
    page_icon="🛵",
    layout="wide",
    initial_sidebar_state="expanded",
)

def inject_green_theme() -> None:
    st.markdown(
        """
        <style>
        /* Primary buttons: rich green normal, light green hover */
        button[kind="primary"],
        button[data-testid="baseButton-primary"],
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button {
            background-color: #0f7640 !important;
            border-color: #0f7640 !important;
            color: #ffffff !important;
            transition: all 0.2s ease-in-out !important;
        }
        button[kind="primary"]:hover,
        button[data-testid="baseButton-primary"]:hover,
        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button:hover {
            background-color: #a7f3d0 !important;
            border-color: #10b981 !important;
            color: #064e3b !important;
        }
        button[kind="primary"]:active,
        button[kind="primary"]:focus,
        .stFormSubmitButton > button:active,
        .stFormSubmitButton > button:focus {
            background-color: #6ee7b7 !important;
            border-color: #059669 !important;
            color: #064e3b !important;
        }
        /* Secondary & all other buttons: light green hover */
        button[kind="secondary"],
        button[data-testid="baseButton-secondary"],
        .stButton > button {
            transition: all 0.2s ease-in-out !important;
        }
        button[kind="secondary"]:hover,
        button[data-testid="baseButton-secondary"]:hover,
        .stButton > button:hover,
        .stButton > button:focus {
            background-color: #d1fae5 !important;
            border-color: #10b981 !important;
            color: #065f46 !important;
        }
        /* Tabs & active underlines in green */
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #0f7640 !important;
            border-bottom-color: #0f7640 !important;
        }
        button[data-baseweb="tab"]:hover {
            color: #10b981 !important;
        }
        /* Download button light green hover */
        .stDownloadButton > button:hover {
            background-color: #d1fae5 !important;
            border-color: #10b981 !important;
            color: #065f46 !important;
        }

        /* Keep inputs & labels readable across System, Light, and Dark modes */
        .uniroute-logo-sub {
            opacity: 0.85;
        }
        /* UniRoute Brand Logo */
        .uniroute-logo-wrap {
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 6px;
        }
        .uniroute-logo-text {
            font-size: 2rem;
            font-weight: 800;
            color: #0f7640;
            letter-spacing: -0.5px;
            line-height: 1.1;
        }
        .uniroute-logo-sub {
            font-size: 0.92rem;
            color: #4b5563;
            margin-bottom: 14px;
        }

        /* Moving Truck Road Animation */
        .road-scene {
            position: relative;
            width: 100%;
            height: 76px;
            background: linear-gradient(180deg, #ecfdf5 0%, #d1fae5 60%, #e5e7eb 60%, #d1d5db 100%);
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid #a7f3d0;
            margin: 8px 0 18px 0;
        }
        .road-surface {
            position: absolute;
            bottom: 0;
            left: 0;
            right: 0;
            height: 30px;
            background: #374151;
        }
        .road-dashes {
            position: absolute;
            bottom: 13px;
            left: 0;
            width: 200%;
            height: 3px;
            background: repeating-linear-gradient(
                90deg,
                #fef08a 0px,
                #fef08a 26px,
                transparent 26px,
                transparent 52px
            );
            animation: dashMove 1.4s linear infinite;
        }
        .moving-truck {
            position: absolute;
            bottom: 16px;
            left: -130px;
            width: 110px;
            height: 48px;
            animation: truckDrive 5.5s linear infinite;
        }
        @keyframes truckDrive {
            0%   { left: -130px; }
            100% { left: calc(100% + 40px); }
        }
        @keyframes dashMove {
            0%   { transform: translateX(0); }
            100% { transform: translateX(-52px); }
        }
        @keyframes truckBounce {
            0%, 100% { transform: translateY(0px); }
            50%      { transform: translateY(-2px); }
        }
        .truck-svg-bob {
            animation: truckBounce 0.35s ease-in-out infinite;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def uniroute_logo_svg(size: int = 44) -> str:
    return f"""
    <svg width="{size}" height="{size}" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
      <rect width="64" height="64" rx="16" fill="#0f7640"/>
      <path d="M16 44C16 32 24 22 36 22H44" stroke="#a7f3d0" stroke-width="5" stroke-linecap="round"/>
      <path d="M39 15L47 22L39 29" stroke="#ffffff" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="17" cy="44" r="6" fill="#ffffff"/>
      <circle cx="34" cy="40" r="4" fill="#6ee7b7"/>
      <circle cx="48" cy="44" r="5.5" fill="#d1fae5"/>
      <path d="M23 43L30 41M38 41L42.5 43" stroke="#d1fae5" stroke-width="2.5" stroke-linecap="round" stroke-dasharray="3 3"/>
    </svg>
    """


def truck_animation_html() -> str:
    return """
    <div class="road-scene">
      <div class="road-surface"></div>
      <div class="road-dashes"></div>
      <div class="moving-truck">
        <svg class="truck-svg-bob" width="110" height="48" viewBox="0 0 110 48" fill="none" xmlns="http://www.w3.org/2000/svg">
          <rect x="6" y="8" width="58" height="28" rx="4" fill="#0f7640"/>
          <rect x="12" y="13" width="46" height="10" rx="2" fill="#d1fae5"/>
          <text x="35" y="21" font-family="Arial, sans-serif" font-size="7" font-weight="bold" fill="#065f46" text-anchor="middle">UNIROUTE</text>
          <path d="M64 16H82C86 16 90 19 92 23L96 28V36H64V16Z" fill="#10b981"/>
          <path d="M68 19H80C83 19 85 21 87 24L89 27H68V19Z" fill="#ecfdf5"/>
          <rect x="92" y="29" width="5" height="4" rx="1" fill="#fef08a"/>
          <rect x="4" y="32" width="6" height="4" rx="1" fill="#9ca3af"/>
          <circle cx="24" cy="37" r="7" fill="#111827"/>
          <circle cx="24" cy="37" r="3" fill="#d1d5db"/>
          <circle cx="80" cy="37" r="7" fill="#111827"/>
          <circle cx="80" cy="37" r="3" fill="#d1d5db"/>
        </svg>
      </div>
    </div>
    """


def normalize_phone(phone: str) -> str:
    return "".join(ch for ch in (phone or "") if ch.isdigit())



# ---------------------------------------------------------------------------
# Database & Security Helpers
# ---------------------------------------------------------------------------
def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def hash_password(password: str, salt: str = "uniroute_v2_salt") -> str:
    return hashlib.sha256(f"{salt}:{password}".encode("utf-8")).hexdigest()


def generate_tracking_id(priority_tier: str) -> str:
    prefix_map = {"P0": "UR-MED", "P1": "UR-COD", "P2": "UR-RAW"}
    prefix = prefix_map.get(priority_tier.upper(), "UR-COD")
    return f"{prefix}-{random.randint(1000, 9999)}"


def init_db() -> None:
    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            phone TEXT,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL,
            vehicle_type TEXT,
            thermal_capable INTEGER DEFAULT 0,
            organization TEXT,
            employee_id TEXT,
            address TEXT,
            nid_verified INTEGER DEFAULT 0,
            created_at TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS kyc_submissions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_email TEXT NOT NULL,
            full_name TEXT NOT NULL,
            nid_number TEXT NOT NULL,
            dob TEXT,
            father_name TEXT,
            mother_name TEXT,
            present_address TEXT,
            permanent_address TEXT,
            mobile_number TEXT,
            nid_front_name TEXT,
            nid_back_name TEXT,
            face_photo_name TEXT,
            status TEXT DEFAULT 'Pending Review',
            submitted_at TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS parcels (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tracking_id TEXT UNIQUE NOT NULL,
            owner_email TEXT NOT NULL,
            assigned_rider_email TEXT,
            title TEXT NOT NULL,
            origin_hub TEXT NOT NULL,
            destination_name TEXT NOT NULL,
            priority_tier TEXT NOT NULL,
            sla_deadline_minutes INTEGER NOT NULL,
            cold_chain INTEGER DEFAULT 0,
            parcel_count INTEGER DEFAULT 1,
            notes TEXT,
            status TEXT DEFAULT 'Pending',
            created_at TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tracking_id TEXT NOT NULL,
            actor_email TEXT NOT NULL,
            action TEXT NOT NULL,
            reason TEXT,
            created_at TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS experiment_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_by TEXT NOT NULL,
            start_hub TEXT NOT NULL,
            algorithm TEXT NOT NULL,
            distance_km REAL NOT NULL,
            time_ms REAL NOT NULL,
            improvement_pct REAL NOT NULL,
            iterations INTEGER NOT NULL,
            stops_count INTEGER NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )

    cur.execute("SELECT COUNT(*) FROM parcels")
    if cur.fetchone()[0] == 0:
        now = datetime.now()
        samples = [
            (
                "UR-MED-4091",
                "demo.rider@uniroute.local",
                "demo.rider@uniroute.local",
                "Insulin & Vaccines",
                "UIU United City Hub",
                "Dhanmondi 27",
                "P0",
                480,
                1,
                3,
                "Cold-chain thermal box required",
                "Dispatched",
                (now - timedelta(hours=2)).isoformat(),
            ),
            (
                "UR-COD-8824",
                "demo.rider@uniroute.local",
                "demo.rider@uniroute.local",
                "Retail COD Parcel",
                "UIU United City Hub",
                "Banani 11",
                "P1",
                1440,
                0,
                5,
                "Ambient commercial stop",
                "Pending",
                (now - timedelta(hours=6)).isoformat(),
            ),
            (
                "UR-RAW-1190",
                "demo.rider@uniroute.local",
                "demo.rider@uniroute.local",
                "Bulk Raw Materials",
                "UIU United City Hub",
                "Mirpur 10",
                "P2",
                4320,
                0,
                12,
                "Fill-in capacity; auto-escalates at 72h",
                "Pending",
                (now - timedelta(hours=74)).isoformat(),
            ),
        ]
        cur.executemany(
            """
            INSERT INTO parcels (
                tracking_id, owner_email, assigned_rider_email, title,
                origin_hub, destination_name, priority_tier, sla_deadline_minutes,
                cold_chain, parcel_count, notes, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            samples,
        )

    conn.commit()
    conn.close()


def load_locations() -> pd.DataFrame:
    if os.path.exists(DATA_CSV):
        return pd.read_csv(DATA_CSV)
    return pd.DataFrame(
        [
            {
                "location_id": 1,
                "location_name": "UIU United City Hub",
                "area": "Badda",
                "district": "Dhaka",
                "upazila": "Badda",
                "sla_window": "Same day",
                "latitude": 23.7979,
                "longitude": 90.4497,
                "is_hub": 1,
            }
        ]
    )


def save_locations(df: pd.DataFrame) -> None:
    os.makedirs(os.path.dirname(DATA_CSV), exist_ok=True)
    df.to_csv(DATA_CSV, index=False)


# ---------------------------------------------------------------------------
# Session State Defaults
# ---------------------------------------------------------------------------
init_db()

if "user" not in st.session_state:
    st.session_state.user = None
if "active_page" not in st.session_state:
    st.session_state.active_page = "Dashboard"
if "last_results" not in st.session_state:
    st.session_state.last_results = None
if "last_selected_locs" not in st.session_state:
    st.session_state.last_selected_locs = None
if "active_tracking_search" not in st.session_state:
    st.session_state.active_tracking_search = ""


# ---------------------------------------------------------------------------
# Authentication Views (Sign Up -> Login -> Automatic Dashboard)
# ---------------------------------------------------------------------------
def render_auth() -> None:
    st.markdown(
        """
        <style>
        .auth-title { font-size: 2rem; font-weight: 700; color: #0f7640; margin-bottom: 0.2rem; }
        .auth-sub { color: #555; margin-bottom: 1.2rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    _, col_m, _ = st.columns([1, 1.4, 1])
    with col_m:
        st.markdown(
            f'<div class="uniroute-logo-wrap">{uniroute_logo_svg(48)}'
            f'<div><div class="uniroute-logo-text">UniRoute</div>'
            f'<div class="uniroute-logo-sub" style="margin-bottom:0;">One Rider. Every Delivery. One Optimized Route.</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(truck_animation_html(), unsafe_allow_html=True)

        tab_login, tab_signup = st.tabs(["Login", "Sign Up"])

        with tab_login:
            if st.session_state.get("signup_success"):
                st.success("Account created successfully! Please log in to open your dashboard.")
                st.session_state.signup_success = False

            with st.form("login_form"):
                identifier = st.text_input(
                    "Email or Phone Number",
                    placeholder="name@example.com or 01XXXXXXXXX",
                ).strip()
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Login", type="primary", use_container_width=True)

                if submitted:
                    id_lower = identifier.lower()
                    id_phone = normalize_phone(identifier)
                    conn = get_conn()
                    if id_phone and "@" not in identifier:
                        rows = conn.execute(
                            "SELECT * FROM users WHERE phone IS NOT NULL AND phone != ''"
                        ).fetchall()
                        row = next((r for r in rows if normalize_phone(r["phone"]) == id_phone), None)
                    else:
                        row = conn.execute(
                            "SELECT * FROM users WHERE LOWER(email) = ?", (id_lower,)
                        ).fetchone()
                    conn.close()
                    if row and row["password_hash"] == hash_password(password):
                        st.session_state.user = dict(row)
                        st.session_state.active_page = "Dashboard"
                        st.rerun()
                    else:
                        st.error("Invalid email/phone number or password.")

        with tab_signup:
            role_choice = st.radio(
                "Account Type",
                ["Delivery Rider", "Operations Manager"],
                horizontal=True,
            )
            with st.form("signup_form"):
                full_name = st.text_input("Full Name")
                email = st.text_input("Email Address").strip().lower()
                phone = st.text_input("Phone Number", placeholder="01XXXXXXXXX")
                password = st.text_input("Password", type="password")
                address = st.text_input("Address")

                vehicle_type = ""
                thermal_capable = 0
                organization = ""
                employee_id = ""
                invite_code = ""

                if role_choice == "Delivery Rider":
                    vehicle_type = st.selectbox("Vehicle Type", ["Motorbike", "Bicycle", "Van", "Mini Truck"])
                    thermal_capable = 1 if st.checkbox("Cold-chain / Thermal box equipped (for P0 Medicine)") else 0
                else:
                    organization = st.text_input("Organization", value="UniRoute Logistics")
                    employee_id = st.text_input("Employee ID")
                    invite_code = st.text_input("Manager Invitation Code", type="password")

                create_btn = st.form_submit_button("Create Account", type="primary", use_container_width=True)

                if create_btn:
                    if not full_name or not email or not password:
                        st.error("Full name, email, and password are required.")
                    elif role_choice == "Operations Manager" and invite_code != MANAGER_CODE:
                        st.error("Invalid Manager Invitation Code.")
                    else:
                        role_db = "rider" if role_choice == "Delivery Rider" else "manager"
                        try:
                            conn = get_conn()
                            conn.execute(
                                """
                                INSERT INTO users (
                                    full_name, email, phone, password_hash, role,
                                    vehicle_type, thermal_capable, organization,
                                    employee_id, address, nid_verified, created_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    full_name,
                                    email,
                                    phone,
                                    hash_password(password),
                                    role_db,
                                    vehicle_type,
                                    thermal_capable,
                                    organization,
                                    employee_id,
                                    address,
                                    1 if role_db == "manager" else 0,
                                    datetime.now().isoformat(),
                                ),
                            )
                            conn.commit()
                            conn.close()
                            st.session_state.signup_success = True
                            st.info("Account created! Switch to the Login tab to sign in.")
                            st.rerun()
                        except sqlite3.IntegrityError:
                            st.error("An account with this email already exists.")


# ---------------------------------------------------------------------------
# Shared Top Header & Sidebar (Matches Google Stitch 4-Frame Layout)
# ---------------------------------------------------------------------------
def render_shell(user: Dict[str, Any]) -> None:
    role_label = "Delivery Rider" if user["role"] == "rider" else "Operations Manager"

    with st.sidebar:
        st.markdown(f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:6px;">{uniroute_logo_svg(32)}<span style="font-size:1.3rem;font-weight:800;color:#0f7640;">UniRoute</span></div>', unsafe_allow_html=True)
        st.caption(f"**{user['full_name']}**\n\n{role_label} · {user['email']}")
        if user["role"] == "rider":
            badge = "✅ NID Verified" if user.get("nid_verified") else "⚠️ NID Pending"
            thermal = "❄️ Thermal Ready" if user.get("thermal_capable") else "Ambient Only"
            st.caption(f"{badge} | {thermal}")
        st.divider()

        nav_items = ["Dashboard", "Add parcel", "Pickup", "liveMapBd"]
        for item in nav_items:
            is_active = st.session_state.active_page == item
            if st.button(
                item,
                key=f"nav_{item}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state.active_page = item
                st.rerun()

        st.divider()
        if st.button("Logout", use_container_width=True):
            st.session_state.user = None
            st.session_state.active_page = "Dashboard"
            st.session_state.last_results = None
            st.rerun()

    c1, c2, c3 = st.columns([1.4, 2.6, 1.2])
    with c1:
        st.markdown(f"#### {st.session_state.active_page}")
    with c2:
        search_val = st.text_input(
            "Tracking code",
            value=st.session_state.active_tracking_search,
            placeholder="Search Tracking Parcel ID (e.g. UR-MED-4091)",
            label_visibility="collapsed",
        ).strip()
        st.session_state.active_tracking_search = search_val
    with c3:
        st.caption(f"Logged in as **{role_label}**")

    fav_cols = st.columns([1, 1, 1, 1, 2])
    for i, label in enumerate(["Dashboard", "Add parcel", "Pickup", "liveMapBd"]):
        with fav_cols[i]:
            if st.button(f"★ {label}", key=f"fav_{label}", use_container_width=True):
                st.session_state.active_page = label
                st.rerun()

    if search_val:
        conn = get_conn()
        found = conn.execute(
            "SELECT * FROM parcels WHERE UPPER(tracking_id) LIKE UPPER(?)",
            (f"%{search_val}%",),
        ).fetchall()
        conn.close()
        with st.expander(f"Tracking Lookup Results for `{search_val}` ({len(found)} found)", expanded=True):
            if found:
                st.dataframe(pd.DataFrame([dict(r) for r in found]), use_container_width=True, hide_index=True)
            else:
                st.warning("No parcel found matching that Tracking Parcel ID.")


# ---------------------------------------------------------------------------
# Frame 1: Dashboard
# ---------------------------------------------------------------------------
def page_dashboard(user: Dict[str, Any]) -> None:
    st.caption(datetime.now().strftime("%A, %d %B %Y"))
    st.markdown(f"## Hello, {user['full_name']}")

    conn = get_conn()
    if user["role"] == "rider":
        parcels_rows = conn.execute(
            "SELECT * FROM parcels WHERE owner_email = ? OR assigned_rider_email = ? ORDER BY id DESC",
            (user["email"], user["email"]),
        ).fetchall()
    else:
        parcels_rows = conn.execute("SELECT * FROM parcels ORDER BY id DESC").fetchall()
    conn.close()

    df_p = pd.DataFrame([dict(r) for r in parcels_rows]) if parcels_rows else pd.DataFrame()

    in_review = int((df_p["status"] == "In Review").sum()) if not df_p.empty else 0
    processing = int(df_p["status"].isin(["Pending", "Dispatched"]).sum()) if not df_p.empty else 0
    cod_count = int((df_p["priority_tier"] == "P1").sum()) if not df_p.empty else 0
    failed_ret = int((df_p["status"] == "Failed").sum()) if not df_p.empty else 0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("In review", in_review)
    k2.metric("Delivery processing", processing)
    k3.metric("COD / P1 active", cod_count)
    k4.metric("Return / Failed", failed_ret)

    st.markdown("### Dispatch priority & latest entries")
    st.caption(
        "P0 Medicine locks to front of route with thermal-eligible riders; "
        "P2 Raw Materials fill remaining capacity with 72h anti-starvation escalation."
    )

    tier_filter = st.radio(
        "Filter Priority Tier",
        ["All", "Medicine · P0", "Commercial · P1", "Raw Material · P2"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if not df_p.empty:
        view_df = df_p.copy()
        if tier_filter == "Medicine · P0":
            view_df = view_df[view_df["priority_tier"] == "P0"]
        elif tier_filter == "Commercial · P1":
            view_df = view_df[view_df["priority_tier"] == "P1"]
        elif tier_filter == "Raw Material · P2":
            view_df = view_df[view_df["priority_tier"] == "P2"]

        cols_show = [
            "tracking_id",
            "title",
            "origin_hub",
            "destination_name",
            "priority_tier",
            "sla_deadline_minutes",
            "cold_chain",
            "status",
        ]
        st.dataframe(view_df[cols_show], use_container_width=True, hide_index=True)

        if user["role"] == "rider":
            st.markdown("#### Update Delivery Status (by Tracking Parcel ID)")
            c1, c2, c3 = st.columns([2, 1.5, 1])
            with c1:
                sel_tid = st.selectbox("Select Tracking ID", view_df["tracking_id"].tolist())
            with c2:
                new_status = st.selectbox("New Status", ["Pending", "Dispatched", "Delivered", "Failed"])
            with c3:
                st.write("")
                st.write("")
                if st.button("Update Status", type="primary", use_container_width=True):
                    conn = get_conn()
                    conn.execute("UPDATE parcels SET status = ? WHERE tracking_id = ?", (new_status, sel_tid))
                    conn.execute(
                        "INSERT INTO audit_logs (tracking_id, actor_email, action, reason, created_at) VALUES (?, ?, ?, ?, ?)",
                        (sel_tid, user["email"], f"Status -> {new_status}", "Rider update", datetime.now().isoformat()),
                    )
                    conn.commit()
                    conn.close()
                    st.success(f"Updated {sel_tid} to {new_status}")
                    st.rerun()
    else:
        st.info("No parcels yet. Use **Pickup** or **Add parcel** to create your first entry.")

    if user["role"] == "manager":
        st.divider()
        st.markdown("### Algorithm Experiment History (Manager)")
        conn = get_conn()
        hist_rows = conn.execute("SELECT * FROM experiment_history ORDER BY id DESC LIMIT 20").fetchall()
        conn.close()
        if hist_rows:
            hist_df = pd.DataFrame([dict(r) for r in hist_rows])
            st.dataframe(hist_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Export Experiment CSV",
                data=hist_df.to_csv(index=False).encode("utf-8"),
                file_name="uniroute_experiments.csv",
                mime="text/csv",
            )
        else:
            st.info("Run a 4-algorithm comparison inside **liveMapBd** to populate experiment history.")


# ---------------------------------------------------------------------------
# Frame 2: Add parcel (Ownership / NID Verification + KYC Gating)
# ---------------------------------------------------------------------------
def page_add_parcel(user: Dict[str, Any]) -> None:
    st.markdown("## Verify your ownership")
    st.caption("Hub Reviewer & Head Office KYC gating remains required before parcel booking/dispatch.")

    if user["role"] == "rider":
        if not user.get("nid_verified"):
            st.warning(
                "**Parcel booking is on hold.** Your account is not verified yet. "
                "Submit your ownership information (NID) below to unlock booking."
            )
        else:
            st.success("Your ownership (NID) is verified! Parcel booking and dispatch are active.")

        with st.expander("Dispatch priority & cold-chain triage reference", expanded=True):
            t1, t2, t3 = st.columns(3)
            t1.error("**Medicine · P0** (`8h · 480m`)\n\nInsulin, vaccines, urgent Rx. Locked to front; thermal rider.")
            t2.info("**Commercial · P1** (`24h · 1440m`)\n\nTime-bound retail & COD parcels. Standard multi-stop TSP.")
            t3.warning("**Raw Material · P2** (`24h+ / 72h cap`)\n\nFill-in bulk capacity; auto-escalates after 72h.")

        with st.form("kyc_form"):
            st.markdown("#### 1. Photograph your NID")
            fc1, fc2 = st.columns(2)
            nid_front = fc1.file_uploader("NID front *", type=["jpg", "jpeg", "png", "webp"])
            nid_back = fc2.file_uploader("NID back *", type=["jpg", "jpeg", "png", "webp"])

            st.markdown("#### 2. Check your details")
            d1, d2 = st.columns(2)
            full_name = d1.text_input("Full name (as on the NID)", value=user["full_name"])
            nid_number = d2.text_input("NID number (10 or 17 digits)")
            d3, d4 = st.columns(2)
            dob = d3.text_input("Date of birth (optional)", placeholder="mm/dd/yyyy")
            father_name = d4.text_input("Father's name (optional)")
            mother_name = st.text_input("Mother's name (optional)")
            present_addr = st.text_input("Present address (optional)")
            permanent_addr = st.text_input("Permanent address (optional)")

            st.markdown("#### 3. Your photo")
            face_photo = st.file_uploader("Your photo *", type=["jpg", "jpeg", "png", "webp"])

            st.markdown("#### 4. Verify your mobile")
            m1, m2 = st.columns(2)
            mobile_num = m1.text_input("Mobile number", value=user.get("phone") or "")
            m2.text_input("Email (optional)", value=user["email"])

            submit_kyc = st.form_submit_button("Submit ownership info", type="primary")
            if submit_kyc:
                if not nid_number or not mobile_num:
                    st.error("NID number and mobile number are required.")
                else:
                    conn = get_conn()
                    conn.execute(
                        """
                        INSERT INTO kyc_submissions (
                            user_email, full_name, nid_number, dob, father_name, mother_name,
                            present_address, permanent_address, mobile_number,
                            nid_front_name, nid_back_name, face_photo_name, status, submitted_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Pending Review', ?)
                        """,
                        (
                            user["email"],
                            full_name,
                            nid_number,
                            dob,
                            father_name,
                            mother_name,
                            present_addr,
                            permanent_addr,
                            mobile_num,
                            nid_front.name if nid_front else "not_uploaded",
                            nid_back.name if nid_back else "not_uploaded",
                            face_photo.name if face_photo else "not_uploaded",
                            datetime.now().isoformat(),
                        ),
                    )
                    conn.commit()
                    conn.close()
                    st.success("Ownership info submitted for Operations Manager review!")
    else:
        st.markdown("### Pending Rider KYC Submissions (Manager Review)")
        conn = get_conn()
        subs = conn.execute("SELECT * FROM kyc_submissions ORDER BY id DESC").fetchall()
        conn.close()
        if not subs:
            st.info("No KYC submissions waiting for review.")
        else:
            for row in subs:
                with st.expander(f"{row['full_name']} ({row['user_email']}) — {row['status']}"):
                    st.write(
                        f"**NID:** `{row['nid_number']}` | **Mobile:** `{row['mobile_number']}` | "
                        f"**Submitted:** {row['submitted_at'][:19]}"
                    )
                    a1, a2 = st.columns(2)
                    if a1.button("Approve Rider", key=f"app_{row['id']}", type="primary"):
                        conn = get_conn()
                        conn.execute("UPDATE kyc_submissions SET status = 'Approved' WHERE id = ?", (row["id"],))
                        conn.execute("UPDATE users SET nid_verified = 1 WHERE email = ?", (row["user_email"],))
                        conn.commit()
                        conn.close()
                        st.success(f"Approved {row['user_email']}")
                        st.rerun()
                    if a2.button("Reject", key=f"rej_{row['id']}"):
                        conn = get_conn()
                        conn.execute("UPDATE kyc_submissions SET status = 'Rejected' WHERE id = ?", (row["id"],))
                        conn.commit()
                        conn.close()
                        st.warning(f"Rejected {row['user_email']}")
                        st.rerun()


# ---------------------------------------------------------------------------
# Frame 3: Pickup (Priority Tier, Cold-Chain, Audit Log & Tracking ID Gen)
# ---------------------------------------------------------------------------
def page_pickup(user: Dict[str, Any]) -> None:
    st.markdown("## Pickup")
    st.caption("Ask a rider to collect today's parcels. P0 medicine dispatches preempt P1/P2 queues.")

    c1, c2 = st.columns(2)
    c1.info("**⚡ Express · Medicine (P0)** — `8h · Preempts`\n\nDedicated cold-chain or urgent Rx dispatch locked to front of route.")
    c2.success("**⇄ Pick-n-Drop · P1 / P2** — `24h+`\n\nStandard commercial (P1) and deferrable bulk runs (P2) with 48–72h anti-starvation.")

    locs_df = load_locations()
    loc_names = locs_df["location_name"].tolist()

    left, right = st.columns([2, 1])
    with left:
        with st.form("pickup_form"):
            st.markdown("### Request a regular pickup")
            title = st.text_input("Parcel / Batch Description", value="Commercial Parcel Batch")
            origin_hub = st.selectbox("Pickup address / hub", loc_names, index=0)
            dest_name = st.selectbox("Destination stop", loc_names, index=min(5, len(loc_names) - 1))

            p1, p2 = st.columns(2)
            tier = p1.selectbox("Dispatch priority tier", ["P0", "P1", "P2"], format_func=lambda x: PRIORITY_LABELS[x])
            default_sla = 480 if tier == "P0" else (1440 if tier == "P1" else 4320)
            sla_min = p2.number_input("SLA deadline (minutes)", min_value=60, max_value=10080, value=default_sla)

            cold_chain = st.checkbox("Requires cold-chain thermal handling (filters eligible riders only)")
            parcel_count = st.number_input("How many parcels? (optional)", min_value=1, max_value=500, value=1)
            notes = st.text_area("Note for rider / priority override reason (audit log)")

            submit_pickup = st.form_submit_button("Request regular pickup", type="primary")
            if submit_pickup:
                tid = generate_tracking_id(tier)
                conn = get_conn()
                conn.execute(
                    """
                    INSERT INTO parcels (
                        tracking_id, owner_email, assigned_rider_email, title,
                        origin_hub, destination_name, priority_tier, sla_deadline_minutes,
                        cold_chain, parcel_count, notes, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Pending', ?)
                    """,
                    (
                        tid,
                        user["email"],
                        user["email"] if user["role"] == "rider" else None,
                        title,
                        origin_hub,
                        dest_name,
                        tier,
                        int(sla_min),
                        1 if cold_chain else 0,
                        int(parcel_count),
                        notes,
                        datetime.now().isoformat(),
                    ),
                )
                conn.execute(
                    "INSERT INTO audit_logs (tracking_id, actor_email, action, reason, created_at) VALUES (?, ?, ?, ?, ?)",
                    (tid, user["email"], f"Created ({tier})", notes or "Regular pickup request", datetime.now().isoformat()),
                )
                conn.commit()
                conn.close()
                st.success(f"Pickup created! Tracking Parcel ID: **{tid}**")
                st.rerun()

    with right:
        st.markdown("### Recent requests")
        conn = get_conn()
        recent = conn.execute(
            "SELECT tracking_id, priority_tier, destination_name, status FROM parcels ORDER BY id DESC LIMIT 6"
        ).fetchall()
        conn.close()
        if recent:
            for r in recent:
                st.write(f"**`{r['tracking_id']}`** · {r['priority_tier']} → {r['destination_name']} ({r['status']})")
        else:
            st.info("No pickup requests yet.")

    if user["role"] == "manager":
        st.divider()
        st.markdown("### Manager Priority Override (Audit Logged)")
        conn = get_conn()
        all_tids = [r["tracking_id"] for r in conn.execute("SELECT tracking_id FROM parcels ORDER BY id DESC").fetchall()]
        conn.close()
        if all_tids:
            oc1, oc2, oc3, oc4 = st.columns([1.4, 1, 2, 1])
            o_tid = oc1.selectbox("Tracking Parcel ID", all_tids)
            o_tier = oc2.selectbox("New Tier", ["P0", "P1", "P2"])
            o_reason = oc3.text_input("Override reason (required)", placeholder="Urgent medical escalation")
            if oc4.button("Apply Override", type="primary", use_container_width=True):
                if not o_reason.strip():
                    st.error("Please provide an audit log reason.")
                else:
                    new_sla = 480 if o_tier == "P0" else (1440 if o_tier == "P1" else 4320)
                    conn = get_conn()
                    conn.execute(
                        "UPDATE parcels SET priority_tier = ?, sla_deadline_minutes = ? WHERE tracking_id = ?",
                        (o_tier, new_sla, o_tid),
                    )
                    conn.execute(
                        "INSERT INTO audit_logs (tracking_id, actor_email, action, reason, created_at) VALUES (?, ?, ?, ?, ?)",
                        (o_tid, user["email"], f"Override -> {o_tier}", o_reason.strip(), datetime.now().isoformat()),
                    )
                    conn.commit()
                    conn.close()
                    st.success(f"Overrode {o_tid} to {o_tier} (logged).")
                    st.rerun()


# ---------------------------------------------------------------------------
# Frame 4: liveMapBd (Folium Map + 4-Algorithm Priority-Aware TSP Optimizer)
# ---------------------------------------------------------------------------
def page_livemap(user: Dict[str, Any]) -> None:
    st.markdown("## liveMapBd — Coverage & Priority-Aware Route Optimizer")
    st.caption(
        "P0 Medicine: Front-locked (Thermal riders) · P1 Commercial: Optimized next · "
        "P2 Raw Materials: Fill-in (auto-escalates at 72h)"
    )

    locs_df = load_locations()

    if user["role"] == "manager":
        with st.expander("Manage Location Dataset (Manager)"):
            with st.form("add_loc_form"):
                lc1, lc2, lc3, lc4 = st.columns(4)
                lname = lc1.text_input("Location Name")
                larea = lc2.text_input("Area", value="Dhaka")
                llat = lc3.number_input("Latitude", value=23.7800, format="%.5f")
                llon = lc4.number_input("Longitude", value=90.4100, format="%.5f")
                if st.form_submit_button("Add Location"):
                    if lname.strip():
                        new_id = int(locs_df["location_id"].max()) + 1 if not locs_df.empty else 1
                        new_row = pd.DataFrame(
                            [
                                {
                                    "location_id": new_id,
                                    "location_name": lname.strip(),
                                    "area": larea.strip(),
                                    "district": "Dhaka",
                                    "upazila": larea.strip(),
                                    "sla_window": "Same day",
                                    "latitude": llat,
                                    "longitude": llon,
                                    "is_hub": 0,
                                }
                            ]
                        )
                        save_locations(pd.concat([locs_df, new_row], ignore_index=True))
                        st.success(f"Added {lname}")
                        st.rerun()

    all_names = locs_df["location_name"].tolist()
    rc1, rc2 = st.columns([1.2, 2.8])
    start_hub = rc1.selectbox("Starting Hub (fixed return point)", all_names, index=0)
    default_stops = [n for n in all_names if n != start_hub][:10]
    selected_stops = rc2.multiselect(
        "Select Delivery Stops",
        options=[n for n in all_names if n != start_hub],
        default=default_stops,
    )

    algo_mode = st.selectbox(
        "Algorithm Mode",
        ["Compare All 4 Algorithms", "Nearest Neighbor", "Hill Climbing (2-opt)", "Simulated Annealing", "Genetic Algorithm (OX)"],
    )

    if st.button("Run Priority-Aware Route Optimization", type="primary"):
        if len(selected_stops) < 2:
            st.error("Please select at least 2 delivery stops.")
        else:
            ordered_names = [start_hub] + selected_stops
            sub_df = locs_df[locs_df["location_name"].isin(ordered_names)].copy()
            sub_df["sort_key"] = sub_df["location_name"].apply(lambda x: ordered_names.index(x))
            sub_df = sub_df.sort_values("sort_key").reset_index(drop=True)

            coords = list(zip(sub_df["latitude"], sub_df["longitude"]))
            dist_matrix = build_distance_matrix(coords)

            conn = get_conn()
            p_rows = conn.execute("SELECT tracking_id, destination_name, priority_tier, created_at FROM parcels").fetchall()
            conn.close()
            p_map = {r["destination_name"]: dict(r) for r in p_rows}

            stops_meta = []
            for idx in range(1, len(sub_df)):
                nm = sub_df.loc[idx, "location_name"]
                if nm in p_map:
                    created_dt = datetime.fromisoformat(p_map[nm]["created_at"])
                    age_hrs = (datetime.now() - created_dt).total_seconds() / 3600.0
                    stops_meta.append(
                        {
                            "matrix_idx": idx,
                            "tracking_id": p_map[nm]["tracking_id"],
                            "priority_tier": p_map[nm]["priority_tier"],
                            "age_hours": age_hrs,
                        }
                    )
                else:
                    stops_meta.append(
                        {
                            "matrix_idx": idx,
                            "tracking_id": f"STOP-{idx:02d}",
                            "priority_tier": "P1",
                            "age_hours": 0.0,
                        }
                    )

            if algo_mode == "Compare All 4 Algorithms":
                results = compare_algorithms(dist_matrix, start_idx=0, stops_meta=stops_meta)
            else:
                single = run_priority_aware_tsp(algo_mode, dist_matrix, start_idx=0, stops_meta=stops_meta)
                single["improvement_pct"] = 0.0
                results = [single]

            st.session_state.last_results = results
            st.session_state.last_selected_locs = sub_df

            conn = get_conn()
            for r in results:
                conn.execute(
                    """
                    INSERT INTO experiment_history (
                        run_by, start_hub, algorithm, distance_km, time_ms,
                        improvement_pct, iterations, stops_count, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        user["email"],
                        start_hub,
                        r["algorithm"],
                        round(r["distance_km"], 3),
                        round(r["time_ms"], 3),
                        round(r["improvement_pct"], 2),
                        r["iterations"],
                        len(selected_stops),
                        datetime.now().isoformat(),
                    ),
                )
            conn.commit()
            conn.close()

    if st.session_state.last_results is not None and st.session_state.last_selected_locs is not None:
        results: List[Dict[str, Any]] = st.session_state.last_results
        sub_df: pd.DataFrame = st.session_state.last_selected_locs

        metrics_df = pd.DataFrame(
            [
                {
                    "Algorithm": r["algorithm"],
                    "Total Distance (km)": round(r["distance_km"], 2),
                    "Execution Time (ms)": round(r["time_ms"], 2),
                    "Improvement (%)": round(r["improvement_pct"], 2),
                    "Iterations": r["iterations"],
                }
                for r in results
            ]
        )
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        chosen_algo_name = st.selectbox("View Route on Folium Map", [r["algorithm"] for r in results])
        chosen = next(r for r in results if r["algorithm"] == chosen_algo_name)

        center_lat = float(sub_df["latitude"].mean())
        center_lon = float(sub_df["longitude"].mean())
        m = folium.Map(location=[center_lat, center_lon], zoom_start=12)

        route_coords = []
        for order_pos, idx in enumerate(chosen["route"]):
            row = sub_df.loc[idx]
            lat, lon = float(row["latitude"]), float(row["longitude"])
            route_coords.append((lat, lon))
            color = "darkgreen" if order_pos == 0 else "blue"
            folium.Marker(
                location=[lat, lon],
                popup=f"Stop {order_pos}: {row['location_name']}",
                tooltip=f"{order_pos}. {row['location_name']}",
                icon=folium.Icon(color=color, icon="home" if order_pos == 0 else "info-sign"),
            ).add_to(m)
        if route_coords:
            route_coords.append(route_coords[0])
            folium.PolyLine(
                route_coords,
                color=ALGO_COLORS.get(chosen_algo_name, "blue"),
                weight=4,
                opacity=0.85,
            ).add_to(m)

        st_folium(m, width=1000, height=450)

        fig, ax = plt.subplots(figsize=(8, 3.2))
        for r in results:
            ax.plot(r["convergence"], label=r["algorithm"], color=ALGO_COLORS.get(r["algorithm"], "gray"))
        ax.set_title("Algorithm Convergence (Distance vs Iteration)")
        ax.set_xlabel("Step / Generation")
        ax.set_ylabel("Distance (km)")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)
        st.pyplot(fig)


# ---------------------------------------------------------------------------
# App Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    inject_green_theme()
    if st.session_state.user is None:
        render_auth()
        return

    user = st.session_state.user
    render_shell(user)

    page = st.session_state.active_page
    if page == "Dashboard":
        page_dashboard(user)
    elif page == "Add parcel":
        page_add_parcel(user)
    elif page == "Pickup":
        page_pickup(user)
    elif page == "liveMapBd":
        page_livemap(user)


if __name__ == "__main__":
    main()
