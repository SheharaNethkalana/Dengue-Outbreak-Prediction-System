import streamlit as st
import os

# Page config


st.set_page_config(
    page_title="Dengue Watch Sri Lanka",
    page_icon="🦟",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Session state defaults
for key, val in [('logged_in', False), ('username', ''), ('login_error', False), ('dark_mode', True)]:
    if key not in st.session_state:
        st.session_state[key] = val

from shared import inject_css, check_login, DATA_PATH_SIM


# Inject custom CSS theme
inject_css(st.session_state.dark_mode)


# Sidebar footer with login/logout and data source info
def create_sidebar_footer():
    if not st.session_state.logged_in:
        st.sidebar.markdown("### 🔐 Admin Login")
        with st.sidebar.form("login_form"):
            uname = st.text_input("Username")
            pword = st.text_input("Password", type="password")
            if st.form_submit_button("Login", use_container_width=True):
                if check_login(uname, pword):
                    st.session_state.logged_in = True
                    st.session_state.username = uname
                    st.session_state.login_error = False
                    st.rerun()
                else:
                    st.session_state.login_error = True
        if st.session_state.login_error:
            st.sidebar.error("Invalid credentials")
    else:
        st.sidebar.markdown(f'<div class="admin-badge">👤 {st.session_state.username}</div>', unsafe_allow_html=True)
        st.sidebar.markdown("<br>", unsafe_allow_html=True)
        if st.sidebar.button("Logout", use_container_width=True):
            st.session_state.logged_in = False
            st.rerun()

    src_label  = "Final_Dataset_simulated.xlsx"
    src_color  = "#2ECC71"
    src_icon   = "🟢 Simulated data active"
    st.sidebar.markdown(
        f'<div style="font-size:11px;color:{src_color};margin-bottom:6px">{src_icon}<br>'
        f'<span style="color:#8A9BBF">{src_label}</span></div>',
        unsafe_allow_html=True
    )
    st.sidebar.markdown(
        f'<div style="font-size:11px;color:#8A9BBF">Epidemiology Unit, Sri Lanka<br>Model: XGBoost · v1.0</div>',
        unsafe_allow_html=True
    )


# Pages setup
page_home = st.Page("views/home.py", title="Home", icon="🏠", default=True)
page_heatmap = st.Page("views/heatmap.py", title="Heatmap", icon="🗺️")
page_predictions = st.Page("views/predictions.py", title="Predictions", icon="📋")
page_district_trends = st.Page("views/district_trends.py", title="District Deep Dive", icon="📊")

page_model_performance = st.Page("views/model_performance.py", title="Model Performance", icon="⚙️")
page_admin_panel = st.Page("views/admin_panel.py", title="Admin Panel", icon="🔧")

public_pages = dict(
    Public=[
        page_home,
        page_heatmap,
        page_predictions,
        page_district_trends
    ]
)

admin_pages = dict(
    Admin=[
        page_model_performance,
        page_admin_panel
    ]
)


# Navigation router
if st.session_state.logged_in:
    pg = st.navigation(public_pages | admin_pages)
else:
    pg = st.navigation(public_pages)

create_sidebar_footer()

pg.run()
