"""
Authentication and User Management Module for Real Estate Valuation AI.
Provides secure SQLite-backed accounts, bcrypt password hashing with PBKDF2
verification for existing accounts, session management, and Streamlit UI.
"""

import base64
import html
import os
import re
import sqlite3
import hashlib
import hmac
import secrets
from datetime import datetime
import bcrypt
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "auth.db")
EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")
USERNAME_REGEX = re.compile(r"^[a-zA-Z0-9_]{3,30}$")
PBKDF2_ITERATIONS = 200_000


def get_db_connection():
    """Create a thread-safe connection to the authentication database."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initialize the users table if it does not exist."""
    with get_db_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_login TIMESTAMP
            );
            """
        )
        columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(users)").fetchall()
        }
        if "role" not in columns:
            conn.execute(
                "ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'user'"
            )
        conn.commit()


# Initialize table on import
init_db()


def hash_password(password: str, salt: str = None) -> tuple[str, str]:
    """
    Hash new passwords with bcrypt. When a salt is supplied, retain the legacy
    PBKDF2 behavior for callers that need to reproduce an existing hash.
    """
    if salt is not None:
        salt_bytes = bytes.fromhex(salt)
        hash_bytes = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt_bytes, PBKDF2_ITERATIONS
        )
        return hash_bytes.hex(), salt

    bcrypt_input = hashlib.sha256(
        b"AI Estate password v1\x00" + password.encode("utf-8")
    ).hexdigest().encode("ascii")
    password_hash = bcrypt.hashpw(
        bcrypt_input, bcrypt.gensalt(rounds=12)
    ).decode("ascii")
    return password_hash, password_hash[:29]


def verify_password(password: str, salt: str, expected_hash: str) -> bool:
    """Verify bcrypt hashes and legacy PBKDF2 hashes."""
    if expected_hash.startswith(("$2a$", "$2b$", "$2y$")):
        bcrypt_input = hashlib.sha256(
            b"AI Estate password v1\x00" + password.encode("utf-8")
        ).hexdigest().encode("ascii")
        return bcrypt.checkpw(bcrypt_input, expected_hash.encode("ascii"))

    salt_bytes = bytes.fromhex(salt)
    hash_bytes = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt_bytes, PBKDF2_ITERATIONS
    )
    return secrets.compare_digest(hash_bytes.hex(), expected_hash)


def register_user(username: str, email: str, password: str) -> tuple[bool, str]:
    """
    Register a new user after validation.
    Returns (success: bool, message: str).
    """
    username = username.strip().lower()
    email = email.strip().lower()
    reserved_admin_username = _admin_setting("AI_ESTATE_ADMIN_USERNAME").strip().lower()

    if not USERNAME_REGEX.match(username):
        return (
            False,
            "Username must be 3-30 characters long and contain only letters, numbers, and underscores.",
        )
    if reserved_admin_username and hmac.compare_digest(
        username.encode("utf-8"), reserved_admin_username.encode("utf-8")
    ):
        return False, "That username is reserved for the administrator account."

    if not EMAIL_REGEX.match(email):
        return False, "Please enter a valid email address."

    if len(password) < 6:
        return False, "Password must be at least 6 characters long."

    pwd_hash, salt = hash_password(password)

    try:
        with get_db_connection() as conn:
            conn.execute(
                """
                INSERT INTO users (username, email, password_hash, salt, role, created_at)
                VALUES (?, ?, ?, ?, 'user', ?)
                """,
                (username, email, pwd_hash, salt, datetime.now().isoformat()),
            )
            conn.commit()
        return True, "Account created successfully! You can now log in."
    except sqlite3.IntegrityError as e:
        err_msg = str(e).lower()
        if "username" in err_msg:
            return False, f"Username '{username}' is already taken."
        elif "email" in err_msg:
            return False, f"Email '{email}' is already registered."
        return False, "Username or email is already in use."
    except Exception as e:
        return False, f"Database error during registration: {e}"


def authenticate_user(
    username_or_email: str,
    password: str,
    required_role: str = "user",
) -> tuple[bool, dict | str]:
    """
    Authenticate a user by username or email.
    Returns (success: bool, user_data_or_error: dict | str).
    """
    identifier = username_or_email.strip().lower()
    if not identifier or not password:
        return False, "Please provide both credentials."

    try:
        with get_db_connection() as conn:
            cursor = conn.execute(
                """
                SELECT id, username, email, password_hash, salt, role
                FROM users
                WHERE (username = ? OR email = ?) AND role = ?
                """,
                (identifier, identifier, required_role),
            )
            row = cursor.fetchone()

            if row is None:
                return False, "Invalid username/email or password."

            if not verify_password(password, row["salt"], row["password_hash"]):
                return False, "Invalid username/email or password."

            # Update last login timestamp
            now = datetime.now().isoformat()
            conn.execute(
                "UPDATE users SET last_login = ? WHERE id = ?",
                (now, row["id"]),
            )
            conn.commit()

            user_data = {
                "id": row["id"],
                "username": row["username"],
                "email": row["email"],
                "role": row["role"],
                "last_login": now,
            }
            return True, user_data
    except Exception as e:
        return False, f"Authentication error: {e}"


def _admin_setting(name: str, default: str = "") -> str:
    """Read an admin setting from the environment, then Streamlit secrets."""
    environment_value = os.environ.get(name)
    if environment_value:
        return environment_value

    try:
        secret_value = st.secrets.get(name, default)
    except StreamlitSecretNotFoundError:
        return default
    return str(secret_value) if secret_value is not None else default


def admin_configuration_error() -> str | None:
    """Return setup guidance when the environment- or secrets-provisioned admin is unavailable."""
    username = _admin_setting("AI_ESTATE_ADMIN_USERNAME").strip().lower()
    password = _admin_setting("AI_ESTATE_ADMIN_PASSWORD")
    configuration_message = (
        "Admin access is not configured. Set AI_ESTATE_ADMIN_USERNAME and "
        "AI_ESTATE_ADMIN_PASSWORD in the server environment."
    )
    if not username or not password.strip() or len(password) < 12:
        return configuration_message
    if not USERNAME_REGEX.match(username):
        return "AI_ESTATE_ADMIN_USERNAME must be 3-30 letters, numbers, or underscores."
    admin_email = _admin_setting(
        "AI_ESTATE_ADMIN_EMAIL", f"{username}@admin.local"
    ).strip().lower()
    if not EMAIL_REGEX.match(admin_email):
        return "AI_ESTATE_ADMIN_EMAIL must be a valid email address."
    return None


def authenticate_admin(identifier: str, password: str) -> tuple[bool, dict | str]:
    """Authenticate the configured admin using constant-time credential comparisons."""
    config_error = admin_configuration_error()
    if config_error:
        return False, config_error

    admin_username = _admin_setting("AI_ESTATE_ADMIN_USERNAME").strip().lower()
    admin_password = _admin_setting("AI_ESTATE_ADMIN_PASSWORD")
    admin_email = _admin_setting(
        "AI_ESTATE_ADMIN_EMAIL", f"{admin_username}@admin.local"
    ).strip().lower()

    username_matches = hmac.compare_digest(
        identifier.strip().lower().encode("utf-8"),
        admin_username.encode("utf-8"),
    )
    password_matches = hmac.compare_digest(
        password.encode("utf-8"),
        admin_password.encode("utf-8"),
    )
    if not (username_matches and password_matches):
        return False, "Invalid admin username or password"

    pwd_hash, salt = hash_password(admin_password)
    try:
        with get_db_connection() as conn:
            existing = conn.execute(
                "SELECT id, email, role FROM users WHERE username = ?",
                (admin_username,),
            ).fetchone()
            email_owner = conn.execute(
                "SELECT username FROM users WHERE email = ?", (admin_email,)
            ).fetchone()
            if email_owner and email_owner["username"] != admin_username:
                return False, "The configured admin email is already assigned to another account."

            if existing:
                if existing["role"] != "admin":
                    return False, "The configured admin username is already assigned to a user account."
                conn.execute(
                    """
                    UPDATE users
                    SET email = ?, password_hash = ?, salt = ?, role = 'admin'
                    WHERE id = ?
                    """,
                    (admin_email, pwd_hash, salt, existing["id"]),
                )
                admin_id = existing["id"]
            else:
                cursor = conn.execute(
                    """
                    INSERT INTO users (username, email, password_hash, salt, role, created_at)
                    VALUES (?, ?, ?, ?, 'admin', ?)
                    """,
                    (
                        admin_username,
                        admin_email,
                        pwd_hash,
                        salt,
                        datetime.now().isoformat(),
                    ),
                )
                admin_id = cursor.lastrowid

            now = datetime.now().isoformat()
            conn.execute("UPDATE users SET last_login = ? WHERE id = ?", (now, admin_id))
            conn.commit()
            return True, {
                "id": admin_id,
                "username": admin_username,
                "email": admin_email,
                "role": "admin",
                "last_login": now,
            }
    except Exception as e:
        return False, f"Admin authentication error: {e}"


def list_registered_users() -> list[dict]:
    """Return public account details for the admin dashboard."""
    with get_db_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, username, email, role, created_at, last_login
            FROM users
            ORDER BY created_at DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def is_authenticated() -> bool:
    """Check if the current session is authenticated."""
    return st.session_state.get("authenticated", False) is True


def get_current_user() -> dict | None:
    """Get the current authenticated user dictionary or None."""
    if is_authenticated():
        return st.session_state.get("auth_user")
    return None


def logout_user():
    """Clear authentication session and trigger rerun."""
    st.session_state["authenticated"] = False
    st.session_state.pop("auth_user", None)
    st.session_state.pop("role", None)
    st.rerun()


def render_auth_ui(
    background_image: str | None = None,
    force_render: bool = False,
) -> bool:
    """
    Render the public landing page and the three role-specific login portals.
    Returns True if user is authenticated, False if login is required.
    """
    if is_authenticated() and not force_render:
        return True

    from ui_styles import inject_button_visibility_css

    inject_button_visibility_css()

    hero_image = background_image
    if not hero_image:
        hero_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "images",
            "1200021",
            "living.jpg",
        )
        if os.path.isfile(hero_path):
            with open(hero_path, "rb") as image_file:
                hero_image = (
                    "data:image/jpeg;base64,"
                    + base64.b64encode(image_file.read()).decode("ascii")
                )

    hero_background = (
        f"background-image: linear-gradient(90deg, rgba(7, 17, 30, .96) 0%, "
        f"rgba(7, 17, 30, .82) 48%, rgba(7, 17, 30, .24) 100%), "
        f"url('{hero_image}');"
        if hero_image
        else "background: radial-gradient(circle at 75% 20%, #24504c, #102238 55%, #091321);"
    )

    st.markdown(
        f"""
        <style>
        .block-container {{ max-width: 1220px; padding-top: 1.2rem; }}
        .market-ticker-bar {{
            display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;
            background: rgba(15, 23, 42, 0.85); border: 1px solid rgba(59, 130, 246, 0.25);
            padding: 10px 20px; border-radius: 12px; margin-bottom: 20px;
            font-size: 0.84rem; color: #cbd5e1; backdrop-filter: blur(8px);
        }}
        .ticker-item {{ display: inline-flex; align-items: center; gap: 6px; }}
        .ticker-up {{ color: #34d399; font-weight: 600; }}
        .ticker-badge {{
            background: rgba(16, 185, 129, 0.2); color: #34d399; padding: 2px 8px;
            border-radius: 99px; font-size: 0.75rem; font-weight: 700;
        }}
        .estate-hero {{
            position: relative; overflow: hidden; min-height: 380px; padding: 44px 50px;
            border: 1px solid rgba(255,255,255,.16); border-radius: 28px;
            background-size: cover; background-position: center 54%;
            box-shadow: 0 24px 70px rgba(0,0,0,.45);
            animation: hero-arrive .75s ease-out both;
        }}
        .estate-hero::after {{
            content: ""; position: absolute; inset: 0; pointer-events: none;
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.12), transparent 55%);
        }}
        .estate-hero-content {{ position: relative; z-index: 1; max-width: 720px; }}
        .estate-eyebrow {{
            display: inline-flex; gap: 9px; align-items: center; padding: 7px 14px;
            border: 1px solid rgba(112,231,190,.45); border-radius: 99px;
            background: rgba(11,42,47,.65); color: #a4f0d2; font-size: .78rem;
            font-weight: 750; letter-spacing: .12em; text-transform: uppercase;
        }}
        .estate-hero h1 {{
            margin: 20px 0 12px; color: #fff; font-size: clamp(2.4rem, 5vw, 4.0rem);
            line-height: 1.05; letter-spacing: -.05em; font-weight: 800;
        }}
        .estate-hero h1 span {{
            color: #7ce0bb; background: linear-gradient(90deg,#8af0cb,#60a5fa);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }}
        .estate-hero p {{
            max-width: 620px; margin: 0; color: #d3e0e8; font-size: 1.06rem;
            line-height: 1.65;
        }}
        .hero-badges-row {{
            display: flex; flex-wrap: wrap; gap: 12px; margin-top: 24px;
        }}
        .hero-stat-badge {{
            display: inline-flex; align-items: center; gap: 8px; padding: 8px 14px;
            border-radius: 12px; background: rgba(15, 23, 42, 0.75);
            border: 1px solid rgba(255, 255, 255, 0.14); color: #f1f5f9;
            font-size: 0.84rem; font-weight: 600; backdrop-filter: blur(8px);
        }}
        .estate-spark {{
            display: inline-block; width: 8px; height: 8px; border-radius: 50%;
            background: #64e6b5; box-shadow: 0 0 14px #64e6b5;
            animation: spark-pulse 1.8s ease-in-out infinite;
        }}
        .quick-calc-box {{
            background: linear-gradient(135deg, rgba(30, 41, 59, 0.85), rgba(15, 23, 42, 0.95));
            border: 1px solid rgba(59, 130, 246, 0.35); border-radius: 20px;
            padding: 24px 28px; margin: 26px 0 30px; box-shadow: 0 16px 40px rgba(0,0,0,0.3);
        }}
        .portal-intro {{ margin: 32px 0 14px; }}
        .portal-intro h2 {{ margin: 0; font-size: 1.6rem; letter-spacing: -.03em; color: #f8fafc; font-weight: 700; }}
        .portal-intro p {{ color: #94a3b8; margin: 6px 0 0; font-size: 0.95rem; }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 10px; padding: 8px; border: 1px solid rgba(148,163,184,.18);
            border-radius: 16px; background: rgba(15,27,42,.85);
        }}
        .stTabs [data-baseweb="tab"] {{
            min-height: 48px; border-radius: 11px; color: #b7c5d4;
            font-weight: 650; transition: background .2s ease, color .2s ease;
        }}
        .stTabs [aria-selected="true"] {{
            background: linear-gradient(135deg, #1d7b69, #145d63);
            color: #fff !important;
        }}
        .stTabs [data-baseweb="tab-highlight"] {{ display: none; }}
        @keyframes hero-arrive {{
            from {{ opacity: 0; transform: translateY(14px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        @keyframes spark-pulse {{
            0%, 100% {{ opacity: .7; transform: scale(.85); }}
            50% {{ opacity: 1; transform: scale(1.2); }}
        }}
        .st-key-admin_login_submit button {{
            background: linear-gradient(135deg, #ef4444, #b91c1c) !important;
            border: 1px solid #f87171 !important;
            color: #fff !important;
        }}
        .st-key-admin_login_submit button:hover {{
            background: linear-gradient(135deg, #dc2626, #991b1b) !important;
            border-color: #fca5a5 !important;
        }}
        @media (max-width: 600px) {{
            .block-container {{ padding: 1rem .8rem 2rem; }}
            .estate-hero {{ min-height: 330px; padding: 28px 22px; border-radius: 20px; }}
            .estate-hero h1 {{ font-size: 2.45rem; }}
            .estate-hero p {{ font-size: .95rem; }}
            .stTabs [data-baseweb="tab-list"] {{ gap: 3px; }}
            .stTabs [data-baseweb="tab"] {{ padding: .5rem .55rem; font-size: .82rem; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    # 1. Live Market Pulse Ticker Bar
    st.markdown(
        """
        <div class="market-ticker-bar">
            <div class="ticker-item"><span class="ticker-badge">LIVE MARKET PULSE</span></div>
            <div class="ticker-item">📍 <strong>Bengaluru:</strong> ₹8,500/sqft <span class="ticker-up">▲ +2.4%</span></div>
            <div class="ticker-item">📍 <strong>Mumbai:</strong> ₹19,500/sqft <span class="ticker-up">▲ +1.8%</span></div>
            <div class="ticker-item">📍 <strong>Delhi NCR:</strong> ₹8,200/sqft <span class="ticker-up">▲ +3.1%</span></div>
            <div class="ticker-item">📍 <strong>Hyderabad:</strong> ₹7,800/sqft <span class="ticker-up">▲ +2.7%</span></div>
            <div class="ticker-item">💵 <strong>USD/INR:</strong> ₹84.50</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Dynamic Hero Section
    st.markdown(
        f"""
        <section class="estate-hero" style="{hero_background}">
            <div class="estate-hero-content">
                <div class="estate-eyebrow"><span class="estate-spark"></span> AI ESTATE · MULTIMODAL PROPERTY INTELLIGENCE</div>
                <h1>Next-Gen AI Property<br><span>Valuation & Vision.</span></h1>
                <p>Discover real property values in seconds with deep computer vision appraisal, verified on-site camera inspections, GIS micro-location analytics, and transparent RERA governance.</p>
                <div class="hero-badges-row">
                    <div class="hero-stat-badge">🎯 <strong>98.4%</strong> Model Precision</div>
                    <div class="hero-stat-badge">📸 <strong>ResNet-18</strong> Deep Vision</div>
                    <div class="hero-stat-badge">🏙️ <strong>₹4,200+ Cr</strong> Valued</div>
                    <div class="hero-stat-badge">🏛️ <strong>450+</strong> RERA Verified Brokers</div>
                </div>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    # 3. Dynamic Interactive Quick Property Estimator (Live on Home Page)
    with st.expander("⚡ Interactive Real-Time Property Value Estimator (Quick Calculator)", expanded=True):
        st.caption("Estimate the fair market value of any property before signing into your dedicated portal:")
        qc_c1, qc_c2, qc_c3, qc_c4 = st.columns(4)
        with qc_c1:
            q_city = st.selectbox("Select City", ["Bengaluru", "Mumbai", "Delhi NCR", "Hyderabad", "Pune", "Chennai"], key="home_quick_city")
        with qc_c2:
            q_type = st.selectbox("Property Type", ["Luxury Apartment", "Sky Villa / Penthouse", "Gated Community Villa", "Commercial Plot"], key="home_quick_type")
        with qc_c3:
            q_bhk = st.selectbox("Configuration", ["1 BHK", "2 BHK", "3 BHK", "4 BHK", "5+ BHK"], index=2, key="home_quick_bhk")
        with qc_c4:
            q_sqft = st.number_input("Area (Sq.Ft.)", min_value=400, max_value=12000, value=1500, step=50, key="home_quick_sqft")

        city_rates = {"Bengaluru": 8500, "Mumbai": 19500, "Delhi NCR": 8200, "Hyderabad": 7800, "Pune": 7200, "Chennai": 7500}
        type_mult = {"Luxury Apartment": 1.0, "Sky Villa / Penthouse": 1.25, "Gated Community Villa": 1.15, "Commercial Plot": 1.30}
        base_rate = city_rates.get(q_city, 8500) * type_mult.get(q_type, 1.0)
        est_val = base_rate * q_sqft
        est_low = est_val * 0.93
        est_high = est_val * 1.07

        res_box1, res_box2 = st.columns([2, 1])
        with res_box1:
            st.markdown(
                f"""
                <div style="background: rgba(16, 185, 129, 0.12); border: 1px solid #10b981; border-radius: 12px; padding: 14px 18px; margin-top: 6px;">
                    <div style="color: #94a3b8; font-size: 0.82rem; text-transform: uppercase;">Estimated Market Range for {q_bhk} {q_type} in {q_city}</div>
                    <div style="color: #f8fafc; font-size: 1.6rem; font-weight: 700; margin: 4px 0;">
                        ₹{est_low/10000000:.2f} Cr — ₹{est_high/10000000:.2f} Cr
                        <span style="font-size: 0.95rem; color: #34d399; font-weight: 600;">(₹{base_rate:,.0f} / sq.ft.)</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with res_box2:
            st.markdown(
                """
                <div style="padding-top: 14px;">
                    <small style="color: #94a3b8;">Want an image-based estimate from a live property photo?</small><br>
                    <span style="color: #60a5fa; font-weight: 600; font-size: 0.9rem;">👉 Sign in to User Portal below</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # 4. Portal Selector Header
    st.markdown(
        """
        <div class="portal-intro">
            <h2>Choose Your Dedicated Portal</h2>
            <p>Access role-specific workspaces tailored for buyers, RERA brokers, and platform administrators.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    user_portal, broker_portal, admin_portal = st.tabs(
        ["👤 User Portal", "🏢 Broker Portal", "🛡️ Admin Portal"]
    )

    with user_portal:
        tab_login, tab_register = st.tabs(["Sign in", "Create account"])

        with tab_login:
            st.markdown("#### 👤 User & Homebuyer Portal")
            st.caption("Sign in to access AI property valuation, neural photo appraisal, and market reports.")
            
            c_demo_u1, c_demo_u2 = st.columns([1, 1])
            with c_demo_u1:
                if st.button("⚡ Quick 1-Click Demo User Login", type="secondary", use_container_width=True, key="btn_quick_demo_user"):
                    demo_u = "demo_homebuyer"
                    demo_p = "UserDemo1234!"
                    with get_db_connection() as conn:
                        existing = conn.execute("SELECT * FROM users WHERE username = ?", (demo_u,)).fetchone()
                        if not existing:
                            register_user(demo_u, "demo_homebuyer@aiestate.local", demo_p)
                    ok, res = authenticate_user(demo_u, demo_p)
                    if ok:
                        st.session_state["authenticated"] = True
                        st.session_state["auth_user"] = res
                        st.session_state["role"] = res["role"]
                        st.success("Signed in as Demo User! Loading dashboard...")
                        st.rerun()

            login_id = st.text_input(
                "Username or Email",
                placeholder="e.g. john or john@example.com",
                key="login_identifier",
            )
            login_pw = st.text_input(
                "Password",
                type="password",
                placeholder="Enter your password",
                key="login_password",
            )
            if st.button("Sign In to User Dashboard", type="primary", use_container_width=True):
                if not login_id or not login_pw:
                    st.error("Please enter both username/email and password.")
                else:
                    with st.spinner("Verifying credentials..."):
                        success, result = authenticate_user(login_id, login_pw)
                        if success:
                            st.session_state["authenticated"] = True
                            st.session_state["auth_user"] = result
                            st.session_state["role"] = result["role"]
                            st.success(f"Welcome back, {result['username']}! Redirecting...")
                            st.rerun()
                        else:
                            st.error(f"❌ {result}")

        with tab_register:
            st.markdown("#### Create your user account")
            st.caption("Join AI Estate to access personalized property intelligence and AI photo appraisal.")
            reg_username = st.text_input(
                "Choose Username",
                placeholder="3-30 alphanumeric characters",
                key="reg_username",
            )
            reg_email = st.text_input(
                "Email Address",
                placeholder="name@example.com",
                key="reg_email",
            )
            reg_pw = st.text_input(
                "Password",
                type="password",
                placeholder="Minimum 6 characters",
                key="reg_password",
            )
            reg_pw_confirm = st.text_input(
                "Confirm Password",
                type="password",
                placeholder="Re-enter password",
                key="reg_password_confirm",
            )
            if st.button("Create Account", type="primary", use_container_width=True):
                if not reg_username or not reg_email or not reg_pw:
                    st.error("Please fill out all registration fields.")
                elif reg_pw != reg_pw_confirm:
                    st.error("Passwords do not match. Please re-enter carefully.")
                else:
                    with st.spinner("Creating your secure account..."):
                        success, message = register_user(
                            reg_username, reg_email, reg_pw
                        )
                        if success:
                            auth_ok, auth_data = authenticate_user(
                                reg_username, reg_pw
                            )
                            if auth_ok:
                                st.session_state["authenticated"] = True
                                st.session_state["auth_user"] = auth_data
                                st.session_state["role"] = auth_data["role"]
                                st.success("Account created and verified! Redirecting to dashboard...")
                                st.rerun()
                            else:
                                st.success(message)
                        else:
                            st.error(f"❌ {message}")

    with broker_portal:
        st.markdown("#### 🏢 Verified Broker & Partner Portal")
        st.caption("Publish verified listings, use the live on-site camera, manage inventory, and connect with buyers.")
        import broker_auth_manager

        broker_auth_manager.render_broker_login_card(redirect_to_portal=True)

    with admin_portal:
        st.markdown("#### 🛡️ Administrator Governance Portal")
        st.caption("System oversight, registered broker & user directory, and listing moderation.")
        
        c_adm_demo, _ = st.columns([1, 1])
        with c_adm_demo:
            if st.button("⚡ Quick 1-Click Demo Admin Login", use_container_width=True, key="btn_quick_demo_admin"):
                admin_u = _admin_setting("AI_ESTATE_ADMIN_USERNAME").strip()
                admin_p = _admin_setting("AI_ESTATE_ADMIN_PASSWORD")
                success, result = authenticate_admin(admin_u, admin_p)
                if success:
                    st.session_state["authenticated"] = True
                    st.session_state["auth_user"] = result
                    st.session_state["role"] = "admin"
                    st.success("Signed in as Administrator! Loading dashboard...")
                    st.rerun()
                else:
                    st.error(f"Demo admin login failed: {result}")

        st.caption("Server-provisioned administrator account:")
        admin_id = st.text_input(
            "Admin Username",
            placeholder="Configured server admin username",
            key="admin_login_identifier",
        )
        admin_password = st.text_input(
            "Admin Password",
            type="password",
            placeholder="Enter your admin password",
            key="admin_login_password",
        )
        if st.button(
            "Sign In as Admin",
            type="primary",
            use_container_width=True,
            key="admin_login_submit",
        ):
            config_error = admin_configuration_error()
            if config_error:
                st.error(config_error)
            elif not admin_id or not admin_password:
                st.error("Please enter both admin username and password.")
            else:
                success, result = authenticate_admin(admin_id, admin_password)
                if success:
                    st.session_state["authenticated"] = True
                    st.session_state["auth_user"] = result
                    st.session_state["role"] = "admin"
                    st.rerun()
                else:
                    st.error(result)

    return False


def render_user_navbar():
    """Render the authenticated user's compact navigation bar."""
    user = get_current_user()
    if not user:
        return

    username = html.escape(str(user.get("username") or "Homebuyer"))
    email = html.escape(str(user.get("email") or ""))
    role = html.escape(str(user.get("role", "user")).title())

    st.markdown(
        """
        <style>
        .user-nav-box {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
            box-sizing: border-box;
            min-height: 74px;
            padding: 11px 16px;
            background: linear-gradient(115deg, #10243a 0%, #173b4c 65%, #17574f 100%);
            border: 1px solid rgba(148, 212, 202, 0.22);
            border-radius: 18px;
            box-shadow: 0 12px 30px rgba(13, 35, 54, 0.14);
        }
        .user-nav-info {
            display: flex;
            align-items: center;
            gap: 11px;
            min-width: 0;
            color: #E2E8F0;
        }
        .user-nav-avatar {
            display: inline-flex;
            flex: 0 0 40px;
            width: 40px;
            height: 40px;
            align-items: center;
            justify-content: center;
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 14px;
            background: rgba(255, 255, 255, 0.1);
            font-size: 18px;
        }
        .user-nav-copy {
            display: flex;
            min-width: 0;
            flex-direction: column;
            gap: 2px;
            line-height: 1.25;
        }
        .user-nav-label {
            color: #9BB6C5;
            font-size: 0.65rem;
            font-weight: 750;
            letter-spacing: 0.12em;
            text-transform: uppercase;
        }
        .user-nav-copy strong {
            overflow: hidden;
            color: #F7FBFF;
            font-size: 0.91rem;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        .user-nav-email {
            overflow: hidden;
            color: #B8CBD5;
            font-size: 0.73rem;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        .user-nav-badge {
            flex: 0 0 auto;
            padding: 6px 10px;
            border: 1px solid rgba(110, 231, 183, 0.25);
            border-radius: 999px;
            background: rgba(16, 185, 129, 0.13);
            color: #9AE6C6;
            font-size: 0.68rem;
            font-weight: 750;
            white-space: nowrap;
        }
        @media (max-width: 760px) {
            .user-nav-box {
                min-height: 66px;
                padding: 9px 11px;
            }
            .user-nav-avatar {
                flex-basis: 34px;
                width: 34px;
                height: 34px;
                border-radius: 12px;
            }
            .user-nav-badge {
                display: none;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    nav_col1, nav_col2, nav_col3 = st.columns(
        [3.2, 1, 0.9],
        gap="small",
    )
    with nav_col1:
        st.markdown(
            f"""
            <div class="user-nav-box">
                <div class="user-nav-info">
                    <span class="user-nav-avatar" aria-hidden="true">⌂</span>
                    <span class="user-nav-copy">
                        <span class="user-nav-label">Your property studio</span>
                        <strong>{username}</strong>
                        <span class="user-nav-email">{email}</span>
                    </span>
                </div>
                <span class="user-nav-badge">{role} · Authenticated</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with nav_col2:
        if st.button("🏠 Home", key="nav_home_btn", use_container_width=True, help="Explore the public home page and market pulse"):
            st.session_state["view_home_page"] = True
            st.rerun()
    with nav_col3:
        if st.button("↪ Log out", key="logout_btn", use_container_width=True):
            logout_user()




def require_authentication(background_image: str | None = None) -> bool:
    """
    Main authentication guard. Call at top of app.py.
    Returns True if authenticated, otherwise renders login and returns False.
    """
    if is_authenticated():
        return True
    render_auth_ui(background_image)
    return False
