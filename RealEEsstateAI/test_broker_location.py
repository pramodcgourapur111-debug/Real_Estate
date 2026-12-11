import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

from geopy.exc import GeocoderTimedOut
from PIL import Image
from streamlit.testing.v1 import AppTest

import broker_manager
import broker_portal_ui
from broker_portal_ui import (
    _city_key,
    _filter_broker_listings_by_query,
    _geocode_broker_property_address,
    _is_new_broker_map_click,
    _listing_gallery_images,
    _display_value,
    _property_contact_links,
    _render_broker_profile_card,
    _render_portfolio_listing_summary,
    _store_broker_pin,
    _sync_broker_pin_from_coordinate_inputs,
)


class BrokerLocationTests(unittest.TestCase):
    def test_contact_actions_use_stored_details_and_hide_missing_or_invalid_values(self):
        links = _property_contact_links(
            {
                "title": "Listed home",
                "broker_phone": "+1 (415) 555-2671",
                "broker_email": "agent@example.com",
            }
        )

        self.assertEqual(
            [label for label, _ in links],
            ["Call Property Agent", "WhatsApp Enquiry", "Send Email"],
        )
        self.assertTrue(links[0][1].startswith("tel:14155552671"))
        self.assertTrue(links[1][1].startswith("https://wa.me/14155552671?"))
        self.assertEqual(links[2][1], "mailto:agent@example.com")
        india_links = _property_contact_links({"broker_phone": "9876543210"})
        self.assertEqual(
            india_links,
            [
                ("Call Property Agent", "tel:9876543210"),
                (
                    "WhatsApp Enquiry",
                    "https://wa.me/919876543210?text=Hello%2C+I+am+enquiring+about+your+listing+%27property%27.",
                ),
            ],
        )
        self.assertEqual(
            _property_contact_links({"broker_phone": "555-0123"}),
            [("Call Property Agent", "tel:5550123")],
        )
        self.assertEqual(
            _property_contact_links(
                {"broker_phone": "not a phone", "broker_email": "not-an-email"}
            ),
            [],
        )
        self.assertEqual(
            _property_contact_links(
                {"broker_phone": "Call +91 9876543210"}
            ),
            [],
        )
        self.assertEqual(_property_contact_links({}), [])

    def test_reverse_geocoding_reports_service_failures(self):
        with patch.object(broker_manager, "Nominatim") as geocoder:
            geocoder.return_value.reverse.side_effect = GeocoderTimedOut(
                "request timed out"
            )

            result = broker_manager.reverse_geocode_coords(12.97, 77.59)

        self.assertIn("request timed out", result["geocoding_error"])

    def test_broker_display_text_removes_markup_and_decodes_entities(self):
        self.assertEqual(
            _display_value(
                "&lt;div&gt;Broker &lt;strong&gt;Name&lt;/strong&gt;"
                "&lt;/div&gt;&nbsp;"
            ),
            "Broker Name",
        )
        self.assertEqual(
            _display_value("<script>alert(1)</script>"),
            "alert(1)",
        )

    def test_listing_card_displays_untrusted_text_as_clean_plain_text(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            app_path = Path(temp_dir) / "broker_card_test.py"
            app_path.write_text(
                """
import streamlit as st
import broker_portal_ui
st.set_page_config(page_title="Broker card test")
original_search = broker_portal_ui.broker_manager.get_nearby_broker_listings
try:
    broker_portal_ui.broker_manager.get_nearby_broker_listings = (
        lambda *args, **kwargs: [{
        "listing_id": "BRK-TEST-HTML",
        "title": "<h3>Injected title</h3>",
        "status": "Active",
        "listing_type": "For Sale",
        "property_type": "Apartment",
        "price_inr": 12000000,
        "area_sqft": 1200,
        "latitude": 12.97,
        "longitude": 77.59,
        "broker_phone": "+1 (415) 555-2671",
        "broker_email": "agent@example.com",
        "distance_km": 1.25,
        "amenities": ["<script>bad()</script>"],
        "description": "<div>Broker description</div>",
        "photo_files": [],
        }]
    )
    broker_portal_ui.render_broker_listings_in_dashboard(12.97, 77.59)
finally:
    broker_portal_ui.broker_manager.get_nearby_broker_listings = original_search
""",
                encoding="utf-8",
            )
            app = AppTest.from_file(str(app_path)).run()

        self.assertFalse(app.exception, f"Listing card failed to render: {app.exception}")
        plain_text = "\n".join(element.value for element in app.text)
        markdown = "\n".join(element.value for element in app.markdown)
        rendered_text = plain_text + "\n" + markdown
        self.assertIn("Injected title", plain_text)
        self.assertIn("bad()", plain_text)
        self.assertIn("Broker description", plain_text)
        for raw_tag in ("<h3>", "</h3>", "<script>", "</script>", "<div>", "&nbsp;"):
            self.assertNotIn(raw_tag, rendered_text)

    def test_broker_profile_card_uses_native_layout_and_valid_contact_links(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            app_path = Path(temp_dir) / "broker_profile_card_test.py"
            app_path.write_text(
                """
import streamlit as st
import broker_portal_ui
st.set_page_config(page_title="Broker profile card test")
broker_portal_ui._render_broker_profile_card({
    "full_name": "Ava <strong>Broker</strong>",
    "agency_name": "North &amp; South Realty",
    "rera_id": "RERA-123",
    "broker_id": "BRK-123",
    "phone": "+1 (415) 555-2671",
    "email": "ava@example.com",
    "broker_verified": True,
})
broker_portal_ui._render_broker_profile_card({
    "full_name": "No email broker",
    "agency_name": "Local Realty",
    "phone": "9876543210",
})
broker_portal_ui._render_broker_profile_card({
    "full_name": "No phone broker",
    "agency_name": "Independent",
    "email": "contact@example.com",
})
broker_portal_ui._render_portfolio_listing_summary({
    "listing_id": "BRK-123",
    "status": "Active",
    "title": "<h3>Property title</h3>",
    "address": "<b>Whitefield</b>",
    "city": "Bengaluru",
    "price_inr": 12000000,
    "area_sqft": 1200,
})
""",
                encoding="utf-8",
            )
            app = AppTest.from_file(str(app_path)).run()

        self.assertFalse(app.exception, f"Broker profile card failed: {app.exception}")
        plain_text = "\n".join(element.value for element in app.text)
        markdown = "\n".join(element.value for element in app.markdown)
        subheaders = "\n".join(element.value for element in app.subheader)
        rendered_text = plain_text + "\n" + markdown + "\n" + subheaders
        self.assertIn("Ava Broker", subheaders)
        self.assertIn("North & South Realty", plain_text)
        self.assertIn("Phone: +1 (415) 555-2671", plain_text)
        self.assertIn("Email: ava@example.com", plain_text)
        self.assertIn("No email broker", subheaders)
        self.assertIn("No phone broker", subheaders)
        self.assertIn("Property title", subheaders)
        self.assertNotIn("<strong>", rendered_text)
        self.assertNotIn("<h3>", rendered_text)
        self.assertNotIn("&amp;", rendered_text)
        link_buttons = app.get("link_button")
        links = [element.proto.url for element in link_buttons]
        self.assertIn("tel:14155552671", links)
        self.assertTrue(any(url.startswith("https://wa.me/14155552671?") for url in links))
        self.assertIn("mailto:ava@example.com", links)
        self.assertFalse(any(url.startswith("mailto:") and "No email" in url for url in links))

    def test_map_and_coordinate_inputs_stay_synchronized(self):
        state = {}
        _store_broker_pin(state, 14.45, 75.92)
        self.assertEqual((state["broker_pin_lat"], state["broker_pin_lon"]), (14.45, 75.92))

        state["broker_lat_input"] = 12.97
        state["broker_lon_input"] = 77.59
        _sync_broker_pin_from_coordinate_inputs(state)
        self.assertEqual((state["broker_pin_lat"], state["broker_pin_lon"]), (12.97, 77.59))

    def test_stale_map_click_is_ignored_after_pin_changes(self):
        state = {}
        self.assertTrue(_is_new_broker_map_click(state, 14.45, 75.92))
        _store_broker_pin(state, 12.97, 77.59)
        self.assertFalse(_is_new_broker_map_click(state, 14.45, 75.92))

    def test_map_clicks_can_be_tracked_independently_per_listing(self):
        state = {}
        self.assertTrue(
            _is_new_broker_map_click(
                state,
                14.45,
                75.92,
                state_key="_listing_a_map_click",
            )
        )
        self.assertTrue(
            _is_new_broker_map_click(
                state,
                14.45,
                75.92,
                state_key="_listing_b_map_click",
            )
        )
        self.assertFalse(
            _is_new_broker_map_click(
                state,
                14.45,
                75.92,
                state_key="_listing_a_map_click",
            )
        )

    def test_coordinate_update_persists_only_valid_gps(self):
        listing = {
            "listing_id": "BRK-TEST-LOCATION",
            "latitude": 12.9716,
            "longitude": 77.5946,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            listings_file = data_dir / "listings.json"
            listings_file.write_text(json.dumps([listing]), encoding="utf-8")
            with (
                patch.object(broker_manager, "BROKER_DATA_DIR", data_dir),
                patch.object(broker_manager, "PHOTOS_DIR", data_dir / "photos"),
                patch.object(broker_manager, "LISTINGS_FILE", listings_file),
            ):
                updated = broker_manager.update_broker_listing_location(
                    "BRK-TEST-LOCATION",
                    14.45,
                    75.92,
                )
                self.assertTrue(updated)
                saved = json.loads(listings_file.read_text(encoding="utf-8"))[0]
                self.assertEqual((saved["latitude"], saved["longitude"]), (14.45, 75.92))

                with self.assertRaises(ValueError):
                    broker_manager.update_broker_listing_location(
                        "BRK-TEST-LOCATION",
                        91,
                        75.92,
                    )

    def test_listing_photo_reader_rejects_paths_outside_photo_storage(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            photos_dir = data_dir / "photos"
            photos_dir.mkdir()
            stored_photo = photos_dir / "listing" / "photo.jpg"
            stored_photo.parent.mkdir()
            stored_photo.write_bytes(b"stored photo")
            outside_photo = data_dir / "outside.jpg"
            outside_photo.write_bytes(b"outside photo")

            with patch.object(broker_manager, "PHOTOS_DIR", photos_dir):
                self.assertEqual(
                    broker_manager.get_broker_listing_photo_bytes(
                        str(stored_photo.relative_to(photos_dir)),
                        "listing",
                    ),
                    b"stored photo",
                )
                self.assertIsNone(
                    broker_manager.get_broker_listing_photo_bytes(
                        str(Path("..") / outside_photo.name),
                        "listing",
                    )
                )
                self.assertIsNone(
                    broker_manager.get_broker_listing_photo_bytes(
                        "listing/photo.jpg",
                        "another-listing",
                    )
                )

    def test_gallery_loads_all_unique_photos_and_persists_listing_metadata(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            listings_file = data_dir / "listings.json"
            listings_file.write_text("[]", encoding="utf-8")
            with (
                patch.object(broker_manager, "BROKER_DATA_DIR", data_dir),
                patch.object(broker_manager, "PHOTOS_DIR", data_dir / "photos"),
                patch.object(broker_manager, "LISTINGS_FILE", listings_file),
                patch.object(
                    broker_manager,
                    "assess_photo_quality",
                    return_value={"quality_score": 86, "stars": 4},
                ),
            ):
                saved_listings = []
                for image_count in (1, 5, 12):
                    photos = []
                    for index in range(image_count):
                        image = Image.new(
                            "RGB",
                            (32, 32),
                            color=(
                                (index * 37 + image_count) % 256,
                                (index * 53 + image_count * 2) % 256,
                                (index * 71 + image_count * 3) % 256,
                            ),
                        )
                        image_buffer = BytesIO()
                        image_format = ("JPEG", "PNG", "WEBP")[index % 3]
                        image.save(image_buffer, format=image_format)
                        photos.append(
                            {
                                "filename": f"room-{index}.{image_format.lower()}",
                                "bytes": image_buffer.getvalue(),
                                "is_primary": False,
                            }
                        )
                    photos[-1]["is_primary"] = True
                    if image_count == 5:
                        photos.append(
                            {
                                **photos[0],
                                "filename": "duplicate.jpg",
                                "is_primary": False,
                            }
                        )

                    saved = broker_manager.save_broker_listing(
                        {
                            "title": f"Property with {image_count} images",
                            "property_age": 0,
                            "carpet_area_sqft": 875.5,
                            "nearby_landmarks": "Broker-entered landmark",
                            "amenities": ["Covered Parking", "CCTV Surveillance"],
                        },
                        photos,
                    )
                    saved_listings.append(saved)
                    reloaded = broker_manager.get_broker_listing(saved["listing_id"])
                    self.assertIsNotNone(reloaded)
                    self.assertEqual(len(reloaded["photo_files"]), image_count)
                    self.assertEqual(len(reloaded["photo_details"]), image_count)
                    self.assertEqual(
                        reloaded["photo_files"][0],
                        reloaded["primary_photo"],
                    )
                    self.assertEqual(reloaded["property_age"], 0)
                    self.assertEqual(reloaded["carpet_area_sqft"], 875.5)
                    self.assertEqual(
                        reloaded["nearby_landmarks"],
                        "Broker-entered landmark",
                    )
                    self.assertEqual(
                        reloaded["amenities"],
                        ["Covered Parking", "CCTV Surveillance"],
                    )
                    gallery, unavailable_count = _listing_gallery_images(reloaded)
                    self.assertEqual(len(gallery), image_count)
                    self.assertEqual(unavailable_count, 0)
                    for gallery_photo in gallery:
                        with Image.open(BytesIO(gallery_photo["bytes"])) as image:
                            image.verify()

                other_listing = dict(saved_listings[0])
                other_listing["listing_id"] = saved_listings[1]["listing_id"]
                other_listing["photo_files"] = saved_listings[0]["photo_files"]
                other_listing["primary_photo"] = saved_listings[0]["primary_photo"]
                other_gallery, unavailable = _listing_gallery_images(other_listing)
                self.assertEqual(other_gallery, [])
                self.assertEqual(unavailable, len(saved_listings[0]["photo_files"]))

    def test_listing_copy_omits_unsupplied_property_claims(self):
        copy = broker_manager.generate_smart_listing_copy(
            {
                "property_type": "Apartment",
                "bedrooms": "Not provided",
                "bathrooms": None,
                "area_sqft": 0,
                "furnishing": "Not provided",
                "floor": 0,
                "address": "",
                "city": "",
                "amenities": [],
                "price_inr": 0,
            }
        )

        self.assertEqual(copy["headline"], "Apartment")
        self.assertEqual(copy["key_features"], ["Property type: Apartment", "Floor: 0"])
        self.assertEqual(
            copy["description"],
            "Broker-provided property details: Property type: Apartment; Floor: 0",
        )

    def test_city_spelling_aliases_match(self):
        self.assertEqual(_city_key("Bangalore"), _city_key("Bengaluru"))
        self.assertEqual(_city_key("Davanagere"), _city_key("Davangere"))

    def test_property_address_lookup_normalizes_whitefield_and_retries_without_pincode(self):
        geocoder = Mock()
        location = Mock(latitude=12.995743, longitude=77.757949)
        geocoder.geocode.side_effect = [None, None, location]

        with patch("geopy.geocoders.Nominatim", return_value=geocoder):
            result = _geocode_broker_property_address(
                "White field",
                "Bengaluru",
                "560001",
                "Karnataka",
            )

        self.assertIs(result, location)
        self.assertEqual(
            [call.args[0] for call in geocoder.geocode.call_args_list],
            [
                "White field, Bengaluru, 560001, Karnataka, India",
                "Whitefield, Bengaluru, 560001, Karnataka, India",
                "Whitefield, Bengaluru, Karnataka, India",
            ],
        )

    def test_broker_listing_search_matches_location_and_property_details(self):
        listings = [
            {
                "city": "Bengaluru",
                "address": "Whitefield",
                "property_type": "Apartment",
                "bedrooms": 2,
                "amenities": ["Covered Parking"],
            },
            {
                "city": "Davangere",
                "address": "Vidyanagar",
                "property_type": "Villa",
                "bedrooms": 4,
            },
        ]

        self.assertEqual(
            _filter_broker_listings_by_query(listings, "WHITEFIELD 2 BHK"),
            [listings[0]],
        )
        self.assertEqual(
            _filter_broker_listings_by_query(listings, "covered parking"),
            [listings[0]],
        )
        self.assertEqual(
            _filter_broker_listings_by_query(listings, "no matching area"),
            [],
        )

    def test_seeded_davangere_listings_are_not_mapped_to_bengaluru(self):
        davangere_listings = broker_manager.get_nearby_broker_listings(
            14.4667,
            75.9167,
            radius_km=5.0,
        )
        bengaluru_listings = broker_manager.get_nearby_broker_listings(
            12.9716,
            77.5946,
            radius_km=5.0,
        )

        active_davangere_listing = "BRK-20261201-8953A3"
        sold_davangere_listing = "BRK-20261201-1B1F23"
        self.assertTrue(
            {active_davangere_listing}.issubset(
                {item["listing_id"] for item in davangere_listings}
            )
        )
        self.assertFalse(
            {active_davangere_listing, sold_davangere_listing}.intersection(
                {item["listing_id"] for item in bengaluru_listings}
            )
        )
        self.assertNotIn(
            sold_davangere_listing,
            {item["listing_id"] for item in davangere_listings},
        )


if __name__ == "__main__":
    unittest.main()
