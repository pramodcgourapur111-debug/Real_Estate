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
import logging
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
logger = logging.getLogger(__name__)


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
    except Exception:
        logger.exception("User registration failed.")
        return False, "We couldn't create your account right now. Please try again later."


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
    except Exception:
        logger.exception("User authentication failed.")
        return False, "Sign-in is temporarily unavailable. Please try again later."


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


def _render_home_feature_cards() -> None:
    """Render public-facing feature navigation without model or dataset diagnostics."""
    features = [
        (
            "property-valuation",
            "AI Property Valuation",
            "Estimate building values from property details and available local rates.",
        ),
        (
            "land-valuation",
            "AI Land Valuation",
            "Estimate vacant, commercial, or agricultural land using plot details.",
        ),
        (
            "image-analysis",
            "AI Property Image Analysis",
            "Review visible property and land characteristics from photos.",
        ),
        (
            "listing-marketing",
            "Property Listing & Marketing",
            "Prepare professional listing copy using confirmed property facts.",
        ),
        (
            "renovation-estimator",
            "Renovation Cost Estimator",
            "Explore indicative budgets for property improvement scenarios.",
        ),
        (
            "broker-portal",
            "Broker Portal",
            "Publish and manage property listings and connect with buyers.",
        ),
        (
            "property-reports",
            "Property Reports",
            "Review valuation details and download available property reports.",
        ),
    ]
    authenticated = is_authenticated()
    project_dir = os.path.dirname(os.path.abspath(__file__))
    living_image = os.path.join(project_dir, "images", "1000102", "living .jpg")
    hero_background = "none"
    if os.path.isfile(living_image):
        with open(living_image, "rb") as image_file:
            encoded_hero_image = base64.b64encode(image_file.read()).decode("ascii")
        hero_background = f'url("data:image/jpeg;base64,{encoded_hero_image}")'

    st.markdown(
        """
        <style>
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #FFFCF7 0%, #F5F0E8 100%);
            border-right: 1px solid #D9C9B4;
        }
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            gap: 0.42rem;
        }
        [data-testid="stSidebar"] .stButton button {
            width: 100%;
            min-height: 42px;
            justify-content: flex-start;
            text-align: left;
            border-radius: 10px;
            border: 1px solid #D9C9B4;
            background: #FFFCF7;
            color: #4B2E24;
            font-size: 0.86rem;
            white-space: normal;
            line-height: 1.25;
        }
        [data-testid="stSidebar"] .stButton button:hover {
            background: #E8DCC8;
            border-color: #C5A880;
            transform: translateX(2px);
        }
        [data-testid="stSidebar"] img {
            border-radius: 12px;
            border: 1px solid #D9C9B4;
            object-fit: cover;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <style>
        .st-key-public_home_hero {{
            position: relative;
            isolation: isolate;
            overflow: hidden;
            border-radius: 24px;
            padding: 1.2rem;
            background: #102A38;
        }}
        .st-key-public_home_hero::before,
        .st-key-public_home_hero::after {{
            content: "";
            position: absolute;
            inset: 0;
            pointer-events: none;
        }}
        .st-key-public_home_hero::before {{
            z-index: 0;
            inset: -8%;
            background-image: {hero_background};
            background-attachment: fixed;
            background-position: center;
            background-size: cover;
            animation: public-home-image-scroll 36s ease-in-out infinite alternate;
        }}
        .st-key-public_home_hero::after {{
            z-index: 1;
            background: linear-gradient(
                100deg,
                rgba(10, 27, 37, 0.94) 0%,
                rgba(10, 27, 37, 0.78) 58%,
                rgba(10, 27, 37, 0.36) 100%
            );
        }}
        .st-key-public_home_hero > div {{
            position: relative;
            z-index: 2;
        }}
        .st-key-public_home_hero h1 {{
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
            font-size: clamp(2.5rem, 5vw, 4.25rem);
            font-weight: 800;
            letter-spacing: -0.045em;
            line-height: 1.06;
        }}
        [data-testid="stAppViewContainer"] .st-key-public_home_hero p {{
            color: #F1F5F4 !important;
            -webkit-text-fill-color: #F1F5F4 !important;
        }}
        .st-key-public_home_hero [data-testid="stCaptionContainer"],
        .st-key-public_home_hero [data-testid="stCaptionContainer"] * {{
            color: #BFE6DD !important;
            -webkit-text-fill-color: #BFE6DD !important;
        }}
        [data-testid="stAppViewContainer"] .st-key-public_home_hero .stButton button {{
            background: #F8F1E7 !important;
            border-color: #F8F1E7 !important;
            color: #2D1B14 !important;
            -webkit-text-fill-color: #2D1B14 !important;
        }}
        [data-testid="stAppViewContainer"] .st-key-public_home_hero .stButton button *,
        [data-testid="stAppViewContainer"] .st-key-public_home_hero .stButton button [data-testid="stMarkdownContainer"] p {{
            color: #2D1B14 !important;
            -webkit-text-fill-color: #2D1B14 !important;
        }}
        @keyframes public-home-image-scroll {{
            from {{ transform: scale(1.05) translateX(-1.5%); }}
            to {{ transform: scale(1.12) translateX(1.5%); }}
        }}
        @media (prefers-reduced-motion: reduce) {{
            .st-key-public_home_hero::before {{
                animation: none;
            }}
        }}
        @media (max-width: 700px) {{
            .st-key-public_home_hero {{
                padding: 0.8rem;
            }}
            .st-key-public_home_hero::after {{
                background: rgba(10, 27, 37, 0.78);
            }}
            .st-key-public_home_hero::before {{
                background-attachment: scroll;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### AI Estate")
        st.caption("Property Intelligence")
        if os.path.isfile(living_image):
            st.image(living_image, use_container_width=True)
        st.markdown("#### Explore")
        for key, title, description in features:
            if st.button(title, key=f"sidebar_feature_{key}", width="stretch"):
                st.session_state["_home_selected_feature"] = title
                if key == "broker-portal":
                    st.switch_page("pages/1_Broker_Portal.py")
                elif authenticated:
                    st.session_state["view_home_page"] = False
                st.rerun()

    with st.container(key="public_home_hero"):
        hero_left, hero_right = st.columns([1.55, 1], gap="large")
        with hero_left:
            st.caption("AI ESTATE · PROPERTY INTELLIGENCE")
            st.title("Real Estate Valuation")
            st.write(
                "Discover, evaluate and explore real estate with practical property "
                "insights for buyers, owners and brokers."
            )
            if st.button("Explore property tools", type="primary", width="stretch"):
                st.session_state["_home_selected_feature"] = "AI Property Valuation"
                if authenticated:
                    st.session_state["view_home_page"] = False
                st.rerun()
        with hero_right:
            if os.path.isfile(living_image):
                st.image(living_image, use_container_width=True)
            else:
                st.markdown(
                    '<div style="min-height:260px;border-radius:16px;background:#E8DCC8;"></div>',
                    unsafe_allow_html=True,
                )
            gallery = st.columns(2, gap="small")
            kitchen_image = os.path.join(project_dir, "images", "1000102", "kitchen.jpg")
            bedroom_image = os.path.join(project_dir, "images", "1000102", "bedroom.jpg")
            for column, image_path in zip(
                gallery,
                (kitchen_image, bedroom_image),
            ):
                if os.path.isfile(image_path):
                    with column:
                        st.image(image_path, use_container_width=True)

    st.subheader("Property tools")
    for key, title, description in features:
        with st.container(border=True):
            left, right = st.columns([3.4, 1], gap="large")
            with left:
                st.markdown(f"#### {title}")
                st.write(description)
            with right:
                if key == "broker-portal":
                    st.page_link(
                        "pages/1_Broker_Portal.py",
                        label="Open Broker Portal",
                        width="stretch",
                    )
                elif st.button(
                    "Open workspace" if authenticated else "Sign in",
                    key=f"home_feature_{key}",
                    width="stretch",
                ):
                    st.session_state["_home_selected_feature"] = title
                    if authenticated:
                        st.session_state["view_home_page"] = False
                    st.rerun()

    selected_feature = st.session_state.get("_home_selected_feature")
    if selected_feature and not authenticated:
        st.info(
            f"Sign in through the User Portal below to access {selected_feature}."
        )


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
    except Exception:
        logger.exception("Administrator authentication failed.")
        return False, "Administrator sign-in is temporarily unavailable. Please try again later."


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

    st.markdown(
        """
        <style>
        .block-container { max-width: 1180px; padding-top: 1.4rem; }
        @media (max-width: 650px) {
            .block-container { padding: 1rem .8rem 2rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    _render_home_feature_cards()
    if is_authenticated():
        st.caption(
            "You are signed in. Choose a workspace above or return to your "
            "property studio."
        )
        return False

    st.divider()
    st.subheader("Sign in or choose a portal")
    st.caption(
        "Sign in or create an account to use property tools. Brokers and "
        "administrators can continue through their dedicated portals."
    )

    user_portal, broker_portal, admin_portal = st.tabs(
        ["User Portal", "Broker Portal", "Admin Portal"]
    )

    with user_portal:
        tab_login, tab_register = st.tabs(["Sign in", "Create account"])

        with tab_login:
            st.markdown("#### User & Homebuyer Portal")
            st.caption("Sign in to access AI property valuation, neural photo appraisal, and market reports.")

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
                            st.error(str(result))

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
                            st.error(str(message))

    with broker_portal:
        st.markdown("#### Verified Broker & Partner Portal")
        st.caption("Publish verified listings, use the live on-site camera, manage inventory, and connect with buyers.")
        import broker_auth_manager

        broker_auth_manager.render_broker_login_card(redirect_to_portal=True)

    with admin_portal:
        st.markdown("#### Administrator Governance Portal")
        st.caption("System oversight, registered broker & user directory, and listing moderation.")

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
        if st.button("Home", key="nav_home_btn", use_container_width=True, help="Explore the public home page and market pulse"):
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
