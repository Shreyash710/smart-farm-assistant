from pathlib import Path

path = Path("src/api/dashboard.py")
text = path.read_text(encoding="utf-8")

marker = """    irrigation = get_irrigation_from_result(
        result
    )
"""

if marker not in text:
    raise SystemExit(
        "Could not find the irrigation marker in dashboard.py"
    )

if "ASK AGROGPT" in text:
    raise SystemExit(
        "AgroGPT dashboard section already appears to be present."
    )

block = r'''
    # =====================================================
    # AGROGPT ADVISORY
    # =====================================================

    st.divider()

    st.subheader(
        "AgroGPT Advisory"
    )

    st.caption(
        "Ask the agricultural assistant using the "
        "current AI findings and sensor readings."
    )

    agro_question = st.text_area(
        "Ask AgroGPT",
        value="What should I do about this crop?",
        key="agro_gpt_question",
        height=90,
    )

    agro_col1, agro_col2 = st.columns(
        [1, 4],
        gap="medium",
    )

    with agro_col1:
        ask_agro_gpt = st.button(
            "Ask AgroGPT",
            type="primary",
            use_container_width=True,
            key="ask_agro_gpt_button",
        )

    if ask_agro_gpt:

        disease_name = (
            disease.get("class")
            if disease.get("available", False)
            else None
        )

        if disease_name:
            disease_name = str(
                disease_name
            ).strip()

        nutrient_name = (
            nutrient.get("class")
            if nutrient.get("available", False)
            else None
        )

        if nutrient_name:
            nutrient_name = str(
                nutrient_name
            ).strip()

        pest_names = []

        for pest_item in pests:

            if not isinstance(
                pest_item,
                dict,
            ):
                continue

            pest_name = pest_item.get(
                "class"
            )

            if pest_name:
                pest_names.append(
                    str(pest_name)
                )

        sensor_payload = {
            "soil_moisture": sensors.get(
                "soil_moisture_pct"
            ),
            "temperature": sensors.get(
                "air_temperature_c"
            ),
        }

        advisory_query = (
            agro_question
        )

        context_parts = []

        if pest_names:
            context_parts.append(
                "Detected pest(s): "
                + ", ".join(pest_names)
                + "."
            )

        if nutrient_name:
            context_parts.append(
                "Nutrient result: "
                + nutrient_name
                + "."
            )

        overall_level = overall.get(
            "level"
        )

        if overall_level:
            context_parts.append(
                "Overall prototype field risk: "
                + str(overall_level)
                + "."
            )

        irrigation_status = irrigation.get(
            "status"
        )

        if irrigation_status:
            context_parts.append(
                "Irrigation advisory: "
                + str(irrigation_status)
                + "."
            )

        if context_parts:
            advisory_query = (
                advisory_query
                + "\n\nCurrent scan context:\n"
                + " ".join(context_parts)
            )

        advisory_payload = {
            "crop": crop,
            "disease": disease_name,
            "weather": {},
            "sensor_readings": sensor_payload,
            "query": advisory_query,
        }

        with st.spinner(
            "AgroGPT is preparing your advisory..."
        ):

            try:

                advisory_response = requests.post(
                    f"{API_URL}/advisory",
                    json=advisory_payload,
                    timeout=120,
                )

                advisory_response.raise_for_status()

                advisory_data = (
                    advisory_response.json()
                )

            except requests.RequestException as exc:

                st.error(
                    "AgroGPT request failed: "
                    f"{exc}"
                )

                advisory_data = None

            except ValueError as exc:

                st.error(
                    "AgroGPT returned invalid JSON: "
                    f"{exc}"
                )

                advisory_data = None

        if advisory_data:

            chatbot_reply = advisory_data.get(
                "chatbot_reply",
                "",
            )

            recommendation = advisory_data.get(
                "recommendation",
                {},
            )

            if chatbot_reply:

                st.markdown(
                    "#### AgroGPT Response"
                )

                st.markdown(
                    chatbot_reply
                )

            with st.expander(
                "View structured AgroGPT recommendation"
            ):

                st.json(
                    recommendation
                )
'''

text = text.replace(
    marker,
    marker + block + "\n",
    1,
)

path.write_text(
    text,
    encoding="utf-8",
)

print(
    "AgroGPT dashboard section added successfully."
)
