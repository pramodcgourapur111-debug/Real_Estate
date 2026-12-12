"""
End-to-End Streamlit App Simulation using Streamlit AppTest.
Verifies authentication guard, dashboard unlock, and photo analysis tab rendering.
"""

from io import BytesIO
import tempfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import pandas as pd
from streamlit.testing.v1 import AppTest
import streamlit as st

import broker_manager
import property_dataset

APP_TEST_DIRECTORY = tempfile.TemporaryDirectory()
APP_TEST_DATA_PATH = Path(APP_TEST_DIRECTORY.name)
property_dataset.DATABASE_PATH = APP_TEST_DATA_PATH / "property_sales.sqlite3"
property_dataset.CSV_PATH = APP_TEST_DATA_PATH / "properties.csv"

print("--- [1] Testing Professional Public Home Page ---")
at = AppTest.from_file("app.py", default_timeout=30)
at.run()
assert not at.exception, f"Unauthenticated session threw exception: {at.exception}"
assert not at.error, f"The public home page should not render validation errors: {at.error}"
assert not at.warning, f"The public home page should not render backend warnings: {at.warning}"
home_content = "\n".join(
    item.value
    for element_type in (at.markdown, at.caption, at.info, at.error, at.warning)
    for item in element_type
)
for internal_message in (
    "Built-up area must",
    "Enter the property's city",
    "Verified-sales model is not ready",
    "approved, valid recent INR sale records",
    "transaction awaits administrator review",
):
    assert internal_message not in home_content, (
        f"Internal valuation diagnostics should not appear on the home page: {internal_message}"
    )
for service in (
    "AI Property Valuation",
    "AI Land Valuation",
    "AI Property Image Analysis",
    "Property Listing & Marketing",
    "Renovation Cost Estimator",
    "Broker Portal",
    "Property Reports",
):
    assert service in home_content, f"The home page should list {service}."
assert not any(
    button.label == "Estimate property value" for button in at.button
), "The public home page must not render a property estimator."
assert any(
    link.label == "Open Broker Portal" for link in at.get("page_link")
), "The Broker Portal should remain directly reachable from the home page."
at.button(key="home_feature_property-valuation").click().run()
assert not at.exception, f"Selecting a home-page service failed: {at.exception}"
assert any(
    "Sign in through the User Portal" in item.value
    and "AI Property Valuation" in item.value
    for item in at.info
), "Unauthenticated users should be guided to sign in for workspace services."

# In unauthenticated state, login card should be rendered
login_inputs = [inp for inp in at.text_input if inp.key in {"login_identifier", "reg_username"}]
assert len(login_inputs) >= 1, "Login/Registration inputs must be rendered for unauthenticated session"
login_tab_labels = [tab.label for tab in at.tabs]
assert "User Portal" in login_tab_labels, "User login portal must be available"
assert "Broker Portal" in login_tab_labels, "Broker login portal must be available"
assert "Admin Portal" in login_tab_labels, "Admin login portal must be available"
assert any(inp.key == "broker_auth_identifier" for inp in at.text_input), "Broker sign-in must be available from the home page"
assert any(inp.key == "admin_login_identifier" for inp in at.text_input), "Admin sign-in must be available from the home page"
demo_login_keys = {
    "btn_quick_demo_user",
    "btn_quick_demo_admin",
    "broker_demo_login_btn",
}
assert not any(button.key in demo_login_keys for button in at.button), (
    "Demo login buttons must not appear in any portal"
)
assert not any(
    "Default Demo Credentials" in caption.value for caption in at.caption
), "Broker demo credentials must not be shown"
print(f"[PASS] Login gate active: {len(at.text_input)} text inputs rendered, unauthenticated session safely stopped at gate.")

print("\n--- [2] Testing Authenticated Session & Dashboard Unlock ---")
broker_listing_search = patch.object(
    broker_manager,
    "get_nearby_broker_listings",
    return_value=[
        {
            "listing_id": "BRK-APPTEST-LOCATION",
            "title": "AppTest nearby property",
            "status": "Active",
            "listing_type": "For Sale",
            "property_type": "Apartment",
            "price_inr": 12_000_000,
            "area_sqft": 1200,
            "latitude": 12.9716,
            "longitude": 77.5946,
            "distance_km": 0.2,
            "amenities": [],
            "description": "Deterministic broker listing for AppTest.",
            "photo_files": [],
        }
    ],
)
broker_listing_search.start()
at_auth = AppTest.from_file("app.py", default_timeout=45)
at_auth.session_state["authenticated"] = True
at_auth.session_state["auth_user"] = {
    "id": 1,
    "username": "tester",
    "email": "tester@example.com",
    "last_login": "2026-11-16T22:20:00"
}
at_auth.session_state["view_home_page"] = True
at_auth.run()
assert any(
    button.key == "home_feature_image-analysis" for button in at_auth.button
), "Authenticated users should see service navigation on the landing page."
at_auth.button(key="home_feature_image-analysis").click().run()
assert not at_auth.exception, (
    f"Opening a service from the authenticated home page failed: {at_auth.exception}"
)
assert not at_auth.session_state["view_home_page"], (
    "Opening a workspace service should return the signed-in user to the dashboard."
)
assert "_home_selected_feature" not in at_auth.session_state, (
    "The selected home-page service should be consumed by dashboard navigation."
)
for key, value in {
    "manual_location_city": "Bengaluru",
    "manual_location_locality": "Whitefield",
    "manual_location_state": "Karnataka",
    "manual_location_latitude": "12.9716",
    "manual_location_longitude": "77.5946",
}.items():
    at_auth.text_input(key=key).set_value(value)
at_auth.run()
at_auth.button(key="apply_manual_location").click().run()
assert not at_auth.exception, f"Authenticated session threw exception: {at_auth.exception}"
at_auth.number_input(key="home_area_input").set_value(0).run()
assert any(
    "positive living area in square feet" in item.value
    for item in at_auth.error
), "Missing building area must be validated in the valuation form."
at_auth.number_input(key="home_area_input").set_value(1200).run()
saved_location_details = dict(at_auth.session_state["selected_location_details"])
at_auth.session_state["selected_location_details"] = {}
at_auth.run()
assert any(
    "Select a city or area" in item.value for item in at_auth.error
), "Missing location must be reported in the valuation form."
at_auth.session_state["selected_location_details"] = saved_location_details
at_auth.run()
assert not at_auth.exception, (
    f"Restoring a valid valuation location failed: {at_auth.exception}"
)
assert any(
    uploader.label == "Upload property photos (optional)"
    for uploader in at_auth.get("file_uploader")
), "The property inspection section must allow image uploads."
assert any(
    "supplemental evidence in the valuation report" in caption.value
    and "do not change the estimated value" in caption.value
    for caption in at_auth.caption
), "Photos must be clearly described as evidence, not a price adjustment."
dashboard_markup = "\n".join(item.value for item in at_auth.markdown)
assert "overflow-wrap: anywhere" in dashboard_markup, (
    "Long alert and caption text must wrap within the viewport"
)
assert "ExchangeRate-API" not in dashboard_markup, (
    "Unrelated exchange-rate detail should not crowd the valuation status"
)
hero_content = "\n".join(item.value for item in at_auth.markdown)
assert "Make your next move" in hero_content, "The user portal must render its refreshed hero"
assert "DATASET MEDIAN VALUE" in hero_content, (
    "The hero must show dataset-backed market context when local records exist"
)

# Verify user navbar rendered
logout_buttons = [btn for btn in at_auth.button if btn.key == "logout_btn"]
assert len(logout_buttons) == 1, "Logout button must be rendered on user navbar"
assert not any(
    btn.key == "nav_to_broker_portal_btn" for btn in at_auth.button
), "The Broker shortcut must not appear on the user navbar"
print("[PASS] User navbar active with Logout button")

# Verify user dashboard tabs. Broker publishing is available on its dedicated
# Streamlit page rather than embedded in the user dashboard.
tabs = at_auth.tabs
tab_labels = [t.label for t in tabs]
print(f"[PASS] Dashboard tabs rendered ({len(tabs)} tabs):")
for label in tab_labels:
    print(f"   - {label}")

assert "AI Photo Analysis" in tab_labels, "AI Photo Analysis tab must be present"
assert "Valuation" in tab_labels, "Valuation tab must be present"
assert "Nearby Properties & Land for Sale" in tab_labels, "Nearby Properties tab must be present"
assert "AI Studio" in tab_labels, "AI Studio tab must be present"
assert not any("Broker Portal" in label for label in tab_labels), "Broker Portal must remain a separate page"
assert any(
    button.label == "Submit for administrator verification"
    for button in at_auth.button
), "Authenticated users must be able to submit completed sales for review"
assert any(
    inp.label == "Transaction reference / registry ID"
    for inp in at_auth.text_input
), "The authenticated sale submission form must collect a unique transaction reference"
assert "Photo Preview" not in tab_labels, "Redundant photo preview tab must be removed"
assert "Inspection Logs" not in tab_labels, "Saved inspection records must not appear in the user portal"
assert len(at_auth.get("camera_input")) == 2, "User valuation flows must use camera capture"
assert at_auth.get("file_uploader"), "User portal must allow property photo uploads"
assert any(
    "Search broker-uploaded properties near your device" in item.value
    for item in at_auth.caption
), "Broker listings must expose a GPS-based nearby search control"
search_listing_button = next(
    (
        button for button in at_auth.button
        if button.label == "Search nearby properties"
    ),
    None,
)
assert search_listing_button is not None, (
    "Broker listing cards must search the selected radius and show nearby properties"
)
search_listing_button.click().run()
broker_listing_search.stop()
assert not at_auth.exception, (
    f"Searching and showing a broker listing map threw an exception: {at_auth.exception}"
)
assert len(at_auth.session_state["_broker_listings_search_coordinates"]) == 2, (
    "Searching near a broker listing must use its GPS coordinates"
)
assert at_auth.session_state["_broker_listing_search_mode"] == "nearby", (
    "Choosing a listing must activate its nearby-property search"
)
assert "_broker_location_map_listing_key" in at_auth.session_state, (
    "The selected broker listing must be shown on a map"
)
assert any(
    "Property location and surrounding area" in item.value
    for item in at_auth.markdown
), "The selected broker listing must render its location map section"
assert any(box.label == "Property record" for box in at_auth.selectbox), (
    "The home dataset selector must be available when local records are loaded"
)
assert any(
    button.label.startswith("Estimate Property Value")
    for button in at_auth.button
), "The Home valuation action must be available on the Valuation page"
assert not any(
    "Could not prepare historical comparables" in item.value
    for item in at_auth.error
), "The canonical CSV schema must not trigger the legacy comparables error"

print("\n--- [2a] Testing Land Photo Valuation Workflow ---")
at_auth.radio(key="asset_type").set_value("Land").run()
assert not at_auth.exception, f"Opening the Land valuation form failed: {at_auth.exception}"
assert any(
    widget.key == "land_plot_area" for widget in at_auth.number_input
), "Selecting Land must show the plot-area input"
at_auth.session_state["selected_location_details"] = {
    "area": "Whitefield",
    "city": "Bengaluru",
    "state": "Karnataka",
    "country": "India",
}
at_auth.session_state["selected_lat"] = None
at_auth.session_state["selected_lon"] = None

plot_photo = BytesIO()
Image.new("RGB", (128, 128), color=(70, 130, 75)).save(plot_photo, format="PNG")
plot_photo_bytes = plot_photo.getvalue()


class UploadedPhoto:
    def __init__(self, name, content):
        self.name = name
        self._content = content

    def getvalue(self):
        return self._content


uploaded_plot_photo = UploadedPhoto("plot-photo.png", plot_photo_bytes)
active_plot_upload = [uploaded_plot_photo]
active_photo_analysis_upload = []
original_file_uploader = st.file_uploader


def provide_plot_photo(*args, **kwargs):
    if kwargs.get("key") == "valuation_photo_uploads":
        return active_plot_upload
    if kwargs.get("key") == "photo_analysis_uploads":
        return active_photo_analysis_upload
    return original_file_uploader(*args, **kwargs)


land_image_analysis = {
    "features": {
        "image_brightness": 0.5,
        "image_sharpness": 0.08,
        "image_finish_score": 3.0,
    },
    "quality_score": 72.0,
    "key_visual_features": ["field"],
    "top_predictions": [],
    "land_visual_cues": {
        "vegetation_area_pct": 35.0,
        "earth_tone_area_pct": 12.0,
        "edge_density_pct": 5.0,
        "recognized_tags": ["field"],
    },
}

with patch("streamlit.file_uploader", side_effect=provide_plot_photo):
    at_auth.run()
    assert not at_auth.exception, f"Uploading a plot photo failed: {at_auth.exception}"
    assert any(
        "plot-photo.png" in str(image.proto)
        for image in at_auth.get("imgs")
    ), "An uploaded plot photo must be previewed in the Valuation form"
    assert any(
        button.label.startswith("Estimate Land Value")
        for button in at_auth.button
    ), "The Land valuation action must be available after uploading a photo"

    import vision_module

    with patch.object(
        vision_module,
        "analyze_land_images",
        return_value=land_image_analysis,
    ) as analyze_plot:
        land_estimate_button = next(
            button for button in at_auth.button
            if button.label.startswith("Estimate Land Value")
        )
        land_estimate_button.click().run()
        assert not at_auth.exception, (
            f"Plot image analysis and valuation failed: {at_auth.exception}"
        )
        assert analyze_plot.call_count == 1
        assert analyze_plot.call_args.args[0] == [plot_photo_bytes]
        assert any(
            "Land photo analysis" in item.value for item in at_auth.markdown
        ), "Successful land image analysis must show its visual cues"
        assert at_auth.session_state["last_land_valuation"]["plot_area_sqft"] > 0
        assert any(
            metric.label == "Total Land Parcel Value (INR)"
            and metric.value != "0"
            for metric in at_auth.metric
        ), "Image analysis plus plot details must render the final land estimate"

    with patch.object(
        vision_module,
        "analyze_land_images",
        side_effect=RuntimeError("test vision service outage"),
    ):
        land_estimate_button = next(
            button for button in at_auth.button
            if button.label.startswith("Estimate Land Value")
        )
        land_estimate_button.click().run()
        assert not at_auth.exception, (
            f"A temporary vision failure must not crash land valuation: {at_auth.exception}"
        )
        assert any(
            "Photo analysis is unavailable" in item.value
            for item in at_auth.warning
        ), "A vision failure must be shown as a warning"
        assert at_auth.session_state["last_land_valuation"]["total_price"] > 0

    active_plot_upload = [UploadedPhoto("broken.png", b"not-an-image")]
    at_auth.run()
    assert not at_auth.exception, f"Invalid plot image crashed the page: {at_auth.exception}"
    assert any(
        "was not used: Invalid or corrupted image" in item.value
        for item in at_auth.warning
    ), "Invalid uploaded images must be rejected with an explicit warning"
    assert not any(
        "broken.png" in str(image.proto) for image in at_auth.get("imgs")
    ), "Invalid image bytes must not be rendered as a photo preview"
    with patch.object(vision_module, "analyze_land_images") as analyze_invalid:
        land_estimate_button = next(
            button for button in at_auth.button
            if button.label.startswith("Estimate Land Value")
        )
        land_estimate_button.click().run()
        analyze_invalid.assert_not_called()
        assert at_auth.session_state["last_land_valuation"]["total_price"] > 0

    active_plot_upload = []
    at_auth.run()
    assert not at_auth.exception, f"Missing plot image crashed the page: {at_auth.exception}"
    with patch.object(vision_module, "analyze_land_images") as analyze_missing:
        land_estimate_button = next(
            button for button in at_auth.button
            if button.label.startswith("Estimate Land Value")
        )
        land_estimate_button.click().run()
        analyze_missing.assert_not_called()
        assert at_auth.session_state["last_land_valuation"]["total_price"] > 0

    print("\n--- [2b] Testing AI Photo Analysis Screen ---")
    active_photo_analysis_upload = [uploaded_plot_photo]
    at_auth.run()
    assert any(
        "plot-photo.png" in str(image.proto)
        for image in at_auth.get("imgs")
    ), "The AI Photo Analysis screen must preview its uploaded image"
    photo_analysis_result = {
        "features": {
            "image_quality": 72.0,
            "image_brightness": 0.5,
            "image_sharpness": 0.08,
        },
        "quality_score": 72.0,
        "top_predictions": [
            {"label": "greenhouse", "confidence": 0.65},
        ],
    }
    import photo_analyzer

    with patch.object(
        photo_analyzer,
        "analyze_images",
        return_value=photo_analysis_result,
    ) as analyze_uploaded_photo:
        at_auth.button(key="btn_run_image_valuation").click().run()
        assert not at_auth.exception, (
            f"AI photo analysis screen failed: {at_auth.exception}"
        )
        analyze_uploaded_photo.assert_called_once_with([plot_photo_bytes])
        assert any(
            item.label == "Photo clarity heuristic" for item in at_auth.metric
        ), "Successful analysis must render the image observations"
        assert at_auth.session_state["latest_image_valuation_result"]["valuation"] is None

    active_photo_analysis_upload = [UploadedPhoto("bad-photo.png", b"invalid")]
    at_auth.run()
    assert any(
        "Invalid or corrupted image" in item.value for item in at_auth.error
    ), "The AI Photo Analysis screen must report invalid image bytes"
    active_photo_analysis_upload = []
    at_auth.run()
    assert any(
        "Capture or upload at least one valid photo" in item.value
        for item in at_auth.info
    ), "The AI Photo Analysis screen must explain when no image is supplied"

    active_photo_analysis_upload = [uploaded_plot_photo]
    at_auth.run()
    with patch.object(
        photo_analyzer,
        "analyze_images",
        side_effect=RuntimeError("test vision service outage"),
    ):
        at_auth.button(key="btn_run_image_valuation").click().run()
        assert not at_auth.exception, (
            f"A temporary vision failure must not crash the photo screen: {at_auth.exception}"
        )
        assert any(
            "Photo analysis or valuation failed" in item.value
            for item in at_auth.error
        ), "The photo screen must show AI analysis failures explicitly"

print("\n--- [3] Testing Admin Role Dashboard ---")
with tempfile.TemporaryDirectory() as temp_dir:
    data_dir = Path(temp_dir)
    with (
        patch.object(broker_manager, "BROKER_DATA_DIR", data_dir),
        patch.object(broker_manager, "LISTINGS_FILE", data_dir / "listings.json"),
        patch.object(broker_manager, "PHOTOS_DIR", data_dir / "photos"),
        patch.object(
            property_dataset,
            "DATABASE_PATH",
            data_dir / "property_sales.sqlite3",
        ),
        patch.object(property_dataset, "CSV_PATH", data_dir / "properties.csv"),
    ):
        broker_manager.init_broker_storage()
        sale_row = pd.DataFrame(
            [
                {
                    "transaction_id": "admin-ui-sale-1",
                    "property_type": "Apartment",
                    "bhk_configuration": "2 BHK",
                    "address": "10 Registry Road",
                    "locality": "Whitefield",
                    "city": "Bengaluru",
                    "state": "Karnataka",
                    "pincode": "560001",
                    "built_up_area_sqft": 1000,
                    "carpet_area_sqft": 800,
                    "sale_price_inr": 10_000_000,
                    "currency": "INR",
                    "sale_date": (
                        pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=60)
                    ).date(),
                    "source": "Sale deed",
                    "verification_reference": "registry-ref-admin-ui",
                    "verified_sale": True,
                }
            ]
        )
        import_result = property_dataset.import_csv_uploads(
            [
                (
                    "admin-ui-sale.csv",
                    sale_row.to_csv(index=False).encode("utf-8"),
                )
            ],
            actor="sale-submit-user",
        )
        assert import_result["pending_records"] == 1
        pending_sale = property_dataset.get_dataset_records(
            "pending_verification"
        ).iloc[0]
        photo_buffer = BytesIO()
        Image.new("RGB", (16, 16), color=(30, 120, 80)).save(
            photo_buffer,
            format="JPEG",
        )
        submitted_listing = broker_manager.save_broker_listing(
            {
                "title": "Admin Review Fixture",
                "property_type": "Apartment",
                "listing_type": "For Sale",
                "price_inr": 12000000,
                "area_sqft": 1200,
                "bedrooms": 2,
                "bathrooms": 2,
                "amenities": ["Covered Parking"],
                "latitude": 12.97,
                "longitude": 77.59,
                "address": "Test Neighborhood",
                "city": "Bengaluru",
                "state": "Karnataka",
                "broker_name": "Review Test Broker",
                "broker_agency": "Review Realty",
                "broker_email": "review@example.com",
                "broker_phone": "+91 90000 00000",
                "rera_id": "TEST/RERA/ADMIN",
                "description": "Fixture submitted for admin review.",
            },
            [
                {
                    "filename": "review.jpg",
                    "bytes": photo_buffer.getvalue(),
                    "is_primary": True,
                }
            ],
        )
        assert submitted_listing["status"] == broker_manager.PENDING_REVIEW_STATUS

        at_admin = AppTest.from_file("app.py", default_timeout=45)
        at_admin.session_state["authenticated"] = True
        at_admin.session_state["auth_user"] = {
            "id": 2,
            "username": "admin_test",
            "email": "admin_test@example.com",
            "role": "admin",
        }
        at_admin.run()
        assert not at_admin.exception, f"Admin session threw exception: {at_admin.exception}"
        assert any("AI Estate Admin" in item.value for item in at_admin.title), "Admin dashboard must render"
        admin_tab_labels = [tab.label for tab in at_admin.tabs]
        assert "User Accounts" in admin_tab_labels, "Admin account overview must render"
        assert "Valuation Dataset" in admin_tab_labels, (
            "The authenticated admin dashboard must expose dataset management"
        )
        assert any(
            selectbox.key == "admin_listing_filter" for selectbox in at_admin.selectbox
        ), "Admin must have a broker listing review queue"
        assert any(
            button.key == f"admin_listing_approve_{submitted_listing['listing_id']}"
            for button in at_admin.button
        ), "Admin must be able to approve a pending broker submission"
        assert any(
            "Broker-submitted description" in item.value
            for item in at_admin.markdown
        ), "Admin review must show the broker-submitted description"
        assert "Valuation" not in admin_tab_labels, "Admin users must not be sent into the user dashboard"
        assert any(
            button.key == "dataset_train_model_disabled" and button.disabled
            for button in at_admin.button
        ), "Model training must be disabled until verified records reach the minimum"
        admin_status = "\n".join(
            item.value
            for element_type in (
                at_admin.markdown,
                at_admin.info,
                at_admin.warning,
                at_admin.success,
            )
            for item in element_type
        )
        assert "Valuation activation:" in admin_status, (
            "Verified-sales readiness diagnostics must remain available to administrators."
        )
        assert any(
            metric.label == "Submitted" and metric.value == "1"
            for metric in at_admin.metric
        ), "Admin dataset dashboard must report submitted records"
        assert any(
            metric.label == "Pending review" and metric.value == "1"
            for metric in at_admin.metric
        ), "Admin dataset dashboard must report pending sale reviews"
        sale_approval_button = next(
            button for button in at_admin.button
            if button.key == f"dataset_approve_{pending_sale['record_id']}"
        )
        assert sale_approval_button.disabled, (
            "Admin cannot approve a transaction until supporting evidence is attached"
        )
        assert any(
            uploader.label == "Attach supporting PDF or image evidence"
            for uploader in at_admin.get("file_uploader")
        ), "Admin must be able to attach supporting documents for review"

        approval_button = next(
            button for button in at_admin.button
            if button.key == f"admin_listing_approve_{submitted_listing['listing_id']}"
        )
        approval_button.click().run()
        assert not at_admin.exception, f"Admin approval threw an exception: {at_admin.exception}"
        approved_listing = broker_manager.get_broker_listing(
            submitted_listing["listing_id"]
        )
        assert approved_listing["status"] == "Active", (
            "Admin approval must publish the broker listing"
        )

print("\n--- [4] Testing Dedicated Broker Portal Page ---")
at_broker_page = AppTest.from_file("pages/1_Broker_Portal.py", default_timeout=45)
at_broker_page.run()
assert not at_broker_page.exception, f"Broker page threw exception: {at_broker_page.exception}"
assert any(
    inp.key == "broker_auth_identifier" for inp in at_broker_page.text_input
), "Dedicated broker page must render broker sign-in"
assert not any(
    button.key == "broker_demo_login_btn" for button in at_broker_page.button
), "Dedicated broker page must not render a demo login button"
at_broker_page.session_state["broker_authenticated"] = True
at_broker_page.session_state["broker_user"] = {
    "full_name": "AppTest Broker",
    "agency_name": "AppTest Agency",
    "broker_id": "apptest-broker",
    "username": "apptest-broker",
    "email": "apptest@example.invalid",
    "phone": "",
    "rera_id": "",
    "broker_verified": False,
}
at_broker_page.run()
assert not at_broker_page.exception, (
    f"Authenticated broker workspace threw an exception: {at_broker_page.exception}"
)
broker_tabs = [tab.label for tab in at_broker_page.tabs]
assert any("Evidence-first Valuation Tools" in label for label in broker_tabs), (
    "Authenticated broker workspace must expose batch valuation tools"
)
assert any(
    uploader.label == "Upload property CSV for batch valuation"
    for uploader in at_broker_page.get("file_uploader")
), "Authenticated broker workspace must expose the batch CSV uploader"

print("\n--- [5] Testing Homepage Broker Sign-In Routing ---")
at_broker_login = AppTest.from_file("app.py", default_timeout=45)
at_broker_login.run()
assert not at_broker_login.exception, (
    f"Homepage broker sign-in threw an exception: {at_broker_login.exception}"
)
assert any(
    button.key == "broker_login_submit_btn" for button in at_broker_login.button
), "Homepage broker sign-in must remain available"
assert not any(
    button.key == "broker_demo_login_btn" for button in at_broker_login.button
), "Homepage broker sign-in must not render a demo login button"

print("\nPASS: ALL STREAMLIT APP TESTS PASSED WITH 100% SUCCESS")
APP_TEST_DIRECTORY.cleanup()
_APP_TEST_WORKFLOWS_COMPLETED = True


def test_app_workflows_completed():
    """Expose the script-style AppTest workflow to pytest collection."""
    assert _APP_TEST_WORKFLOWS_COMPLETED
