import streamlit as st
import os
import pandas as pd
from pathlib import Path
from streamlit_folium import st_folium
from map_utils import create_request_map, create_heatmap
from attribute_library import get_attributes_for_problem, get_required_attributes
from REQreate.webapp.network_utils import list_networks
from REQreate.webapp.job_queue import get_job_queue
from datetime import datetime, timezone
from REQreate import __version__
from REQreate.webapp.core import (
    InstanceSettings,
    build_instance_config,
    config_filename,
    create_zip_bytes,
    custom_attribute_entry,
    find_instance_folders,
    find_network_files,
    has_request_columns,
    list_csv_files,
    list_request_files,
    load_network_csv,
    other_instance_folders,
    prepare_requests_for_map,
    request_statistics,
    save_config,
    REQUEST_COLUMNS,
)

st.set_page_config(
    page_title="REQreate",
    page_icon=":material/route:",
    layout="wide"
)

# Small additions the theme cannot express: heading sizes, quiet attribute
# chips, tabular figures and the sidebar wordmark. Colours and fonts come
# from the theme (theme.py and .streamlit/config.toml).
st.html("""
<style>
h1 { font-size: 1.875rem !important; }
h2 { font-size: 1.375rem !important; }
h3 { font-size: 1.125rem !important; }
h4 { font-size: 1rem !important; }
[data-testid="stMetricValue"], [data-testid="stDataFrame"] { font-variant-numeric: tabular-nums; }
[data-testid="stMetricValue"] { font-size: 1.75rem; font-weight: 500; }
span[data-tag] { background: #ffffff !important; color: #171717 !important;
                 box-shadow: inset 0 0 0 1px #e5e5e5; }
span[data-tag] svg { color: #737373; fill: currentColor; }
.req-brand { display: flex; align-items: center; gap: 10px; margin: 4px 0; }
.req-name { font-size: 18px; font-weight: 600; color: #171717; }
.req-mark { position: relative; display: inline-block; width: 28px; height: 10px; }
.req-mark i { position: absolute; top: 0; box-sizing: border-box; width: 10px; height: 10px; border-radius: 50%; }
.req-mark .req-line { top: 4px; left: 5px; width: 18px; height: 1.5px; border-radius: 0; background: #171717; }
.req-mark .req-origin { left: 0; background: #0f766e; }
.req-mark .req-dest { right: 0; background: #ffffff; border: 1.5px solid #171717; }
.req-tagline { color: #525252; font-size: 13px; line-height: 20px; margin: 0 0 8px; }
</style>
""")

# The route mark: an origin (filled) joined to a destination (open), the
# same two markers that show requests on the map.
st.sidebar.html("""
<div class="req-brand">
  <span class="req-mark" aria-hidden="true"><i class="req-line"></i><i class="req-origin"></i><i class="req-dest"></i></span>
  <span class="req-name">REQreate</span>
</div>
<p class="req-tagline">On-demand transport instances from real OpenStreetMap road networks</p>
""")

job_queue = get_job_queue(str(Path.cwd().resolve()))

# Sidebar for navigation
page = st.sidebar.radio(
    "Navigation",
    ["New instance", "Networks", "Queue", "Instances", "Documentation"],
    label_visibility="collapsed",
)


def format_timestamp(value):
    """An ISO timestamp from the queue as YYYY-MM-DD HH:MM in local time."""
    if not value:
        return "—"
    return datetime.fromisoformat(value).astimezone().strftime("%Y-%m-%d %H:%M")


def format_duration(seconds):
    """Seconds as 42s, 14m 38s or 2h 05m."""
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m {seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


if page == "Queue":
    st.title("Queue")
    st.caption("Network downloads and instance generations run one at a time, in order")

    @st.fragment(run_every="3s")
    def show_queue():
        if job_queue.paused:
            st.info("Saved jobs are paused after restart. Press Resume to run them.")
        with st.container(horizontal=True):
            if st.button("Resume"):
                job_queue.resume()
                st.rerun()
            if st.button("Clear finished"):
                job_queue.clear_finished()
                st.rerun()
        jobs = job_queue.jobs()
        if not jobs:
            st.info("No jobs yet. Download a network or generate an instance to add one.")
            return
        now = datetime.now(timezone.utc)
        rows = []
        for job in jobs:
            parameters = job["parameters"]
            started = job["started"]
            end = datetime.fromisoformat(job["finished"]) if job["finished"] else now
            duration = format_duration((end - datetime.fromisoformat(started)).total_seconds()) if started else "—"
            rows.append({
                "Job": job["id"][:8],
                "Type": job["type"],
                "Network/config": parameters.get("place") or (
                    f'{parameters.get("network", "")} / {Path(parameters["config"]).name}'
                ),
                "Status": job["status"],
                "Created": format_timestamp(job["created"]),
                "Duration": duration,
                "Exit code": job["exit_code"],
            })
        st.dataframe(rows, hide_index=True, use_container_width=True)
        for job in jobs:
            if job["status"] in {"queued", "running"}:
                if st.button(f'Cancel {job["type"]} {job["id"][:8]}', key=f'cancel_{job["id"]}'):
                    job_queue.cancel(job["id"])
                    st.rerun()
            if job["status"] == "running":
                st.subheader(f'Live log · {job["id"][:8]}')
                st.code(job_queue.tail(job["id"]) or "Waiting for output…", language=None)
            elif job["status"] in {"failed", "done", "cancelled", "interrupted"}:
                with st.expander(f'Log · {job["type"]} {job["id"][:8]} · {job["status"]}'):
                    st.code(job_queue.tail(job["id"]) or "No output.", language=None)

    show_queue()

elif page == "Networks":
    st.title("Networks")
    st.caption("Road networks downloaded from OpenStreetMap, ready to generate instances on")
    networks = list_networks()
    if networks:
        st.dataframe(
            [
                {
                    "Network": network["name"],
                    "Last modified": network["modified"],
                    "Folder size": f'{network["size_bytes"] / 1024 ** 2:.1f} MB',
                }
                for network in networks
            ],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("No networks have been built yet.")

    with st.form("network_form", enter_to_submit=False):
        st.subheader("Download network")
        place_name = st.text_input(
            "Place or network name",
            placeholder="Maastricht, Netherlands",
        )
        source = st.radio("Build from", ["Place name", "Point and radius"])
        areas_text = st.text_area(
            "Areas (optional, one per line)",
            placeholder="Place names or OSM ids such as R12345 that together make the network area.\n"
                        "Leave empty to use the name above. Use 'Find place' to look up ids.",
        )
        point = None
        dist = None
        if source == "Point and radius":
            col1, col2, col3 = st.columns(3)
            with col1:
                lon = st.number_input("Longitude", value=4.4777, format="%.6f")
            with col2:
                lat = st.number_input("Latitude", value=50.9307, format="%.6f")
            with col3:
                dist = st.number_input("Radius (meters)", min_value=1, value=1000)
            point = (lon, lat)
        fixed_lines = st.selectbox("Public transport fixed lines", ["None", "osm"])
        with st.container(horizontal=True):
            build_submitted = st.form_submit_button("Download network", type="primary")
            find_submitted = st.form_submit_button("Find place")

    areas = [line.strip() for line in areas_text.splitlines() if line.strip()]
    if find_submitted:
        from REQreate.retrieve_network import suggest_places
        for query in areas or [place_name.strip()]:
            if not query:
                st.error("Enter a place name or an area to search for.")
                continue
            try:
                matches = suggest_places(query)
            except Exception as error:
                st.error(f"Search for '{query}' failed: {error}")
                continue
            st.markdown(f"**Matches for {query}**")
            if matches:
                st.dataframe(pd.DataFrame(matches, columns=["OSM id", "Type", "Name"]), hide_index=True)
            else:
                st.warning("No matches. Try the local-language name, or list the municipalities it covers.")

    if build_submitted:
        if not place_name.strip():
            st.error("Enter a place or network name.")
        else:
            try:
                job, position = job_queue.submit_network(
                    place_name.strip(),
                    point=point,
                    dist=dist,
                    fixed_lines=None if fixed_lines == "None" else fixed_lines,
                    areas=areas or None,
                )
                st.success(f"Added to the queue (position {position})")
                st.info("Follow progress on the Queue page.")
            except Exception as error:
                st.error(f"Could not add network to the queue: {error}")
                st.exception(error)

elif page == "New instance":
    st.title("New instance")
    st.caption("Synthetic passenger requests on a network you have downloaded")
    built_networks = list_networks()
    if not built_networks:
        st.info("No networks yet: download one on the Networks page")
        st.stop()
    network_options = [network["name"] for network in built_networks]
    
    # Problem Type Selection - OUTSIDE FORM for immediate updates
    problem_type = st.selectbox(
        "Problem type",
        ["DARP", "ODBRP", "Patient Transport"],
        help="DARP: Origin/Destination coordinates (general ride-sharing). ODBRP: Bus stops origin/destination (bus-based systems). Patient Transport: Non-urgent medical transportation with hospital destinations"
    )
    
    # Show info for Patient Transport
    if problem_type == "Patient Transport":
        st.info("""
Patient transport generates non-urgent medical trips.

- Origins: random locations, standing for patient homes
- Destinations: hospitals and clinics from OpenStreetMap
- Time windows: flexible pickup windows with appointment deadlines
- Ride limits: at most 150% of the direct time per trip, plus a daily maximum
- Service time: 3 to 5 minutes for patient assistance

The network needs hospital data. Add it with `python add_hospitals_to_existing_network.py "Location"`.
""")
    
    available_attrs = get_attributes_for_problem(problem_type)
    required_attrs = get_required_attributes(problem_type)
    attr_options = list(available_attrs.keys())

    # The essentials come first, with the Generate button straight after them.
    # Everything else has a sensible default and sits in collapsed sections
    # below; widgets after the submit button still belong to the form, so
    # changes made there are applied when Generate Instance is pressed.
    with st.form("instance_form", enter_to_submit=False):
        st.subheader("Instance")
        col1, col2 = st.columns(2)

        with col1:
            place_name = st.selectbox(
                "Network",
                network_options,
                help="Choose a network built on the Networks page",
            )
            num_requests = st.number_input("Number of requests", min_value=1, value=10, help="Total passenger requests to generate")

        with col2:
            start_time = st.time_input("Start time", value=pd.to_datetime("07:00").time(), help="Earliest request arrival time")
            end_time = st.time_input("End time", value=pd.to_datetime("08:00").time(), help="Latest request arrival time")

        submitted = st.form_submit_button("Generate instance", type="primary", use_container_width=True)
        st.caption("Everything else uses default values. Open the sections below to change them.")

        with st.expander("Output and replicates"):
            col1, col2 = st.columns(2)
            with col1:
                output_name = st.text_input(
                    "Output folder name",
                    value="",
                    placeholder="Defaults to the network name",
                    key="output_name",
                    help="Name for the output folder (defaults to network name)"
                )
            with col2:
                replicate_num = st.number_input("Replicate number", min_value=0, value=1, help="Generate multiple instances with same configuration (used as random seed)")

        with st.expander("Vehicle and walking"):
            col1, col2 = st.columns(2)
            with col1:
                vehicle_speed = st.number_input("Vehicle speed (km/h)", min_value=5.0, value=20.0, step=5.0, help="Average vehicle speed for travel time calculations")
                max_walking_distance = st.number_input("Max walking distance (m)", min_value=100, value=1000, step=100, help="Maximum distance passengers can walk to/from bus stops")
            with col2:
                walk_speed = st.number_input("Walking speed (km/h)", min_value=1.0, value=5.0, step=0.5, help="Average walking speed for passengers")
            st.caption("Bus stations, schools and hospitals come from OpenStreetMap automatically")

        with st.expander("Advanced settings"):
            col1, col2 = st.columns(2)
            with col1:
                dynamism = st.slider("Dynamism", min_value=0.0, max_value=1.0, value=0.0, step=0.1,
                                   help="Fraction of requests that arrive dynamically during operation. 0 = all requests known in advance (static), 1 = all requests arrive in real-time (dynamic)")
                max_delay = st.number_input("Max delay (seconds)", min_value=0, value=600,
                                           help="Maximum ride time increase allowed (compared to direct trip). Represents passenger tolerance for detours")
            with col2:
                reaction_time = st.number_input("Reaction time (seconds)", min_value=0, value=120,
                                               help="Time between request arrival and desired pickup. Lower values = more urgent requests")
                request_distribution = st.selectbox(
                    "Request distribution",
                    ["uniform", "rank_model"],
                    help="How to distribute requests spatially: uniform = random across network, rank_model = based on POI density"
                )
            use_travel_time = st.checkbox("Use travel time matrix", value=True,
                                        help="Use precomputed travel times (recommended for accuracy)")
            compute_zone_probabilities = st.checkbox(
                "Compute zone travel probabilities", value=False,
                help="Downloads points of interest from OpenStreetMap (can add tens of minutes "
                     "for a large city) and writes zone ranks and travel probabilities between "
                     "zones to the csv folder. Not needed for uniform request generation.")

    # Attribute selection stays outside the form so it updates immediately.
    with st.expander(f"Request attributes ({problem_type})"):
        selected_attrs = st.multiselect(
            "Attributes to include",
            options=attr_options,
            default=required_attrs.copy(),
            help="Select which attributes to include in your instance. Required attributes are pre-selected.",
            key=f"selected_attrs_{problem_type}"
        )
        if st.checkbox("Show attribute descriptions", key=f"show_attr_descriptions_{problem_type}"):
            for attr_name in attr_options:
                attr_info = available_attrs[attr_name]
                required = "required" if attr_name in required_attrs else "optional"
                st.markdown(f"`{attr_name}` :gray[{required}]")
                st.caption(attr_info['description'])

    # Validate that all required attributes are selected
    missing_required = [attr for attr in required_attrs if attr not in selected_attrs]
    if missing_required:
        st.error(f"Missing required attributes: {', '.join(missing_required)}")

    # Initialize session state for custom attributes
    if 'custom_attrs' not in st.session_state:
        st.session_state.custom_attrs = []

    custom_label = "Custom attributes"
    if st.session_state.custom_attrs:
        custom_label += f" ({len(st.session_state.custom_attrs)} added)"
    with st.expander(custom_label):
        # Show existing custom attributes
        if st.session_state.custom_attrs:
            st.markdown("**Added**")
            for idx, attr in enumerate(st.session_state.custom_attrs):
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.code(f"{attr['name']} ({attr['type']})", language="text")
                with col2:
                    if st.button("Remove", key=f"remove_{idx}", help="Remove this attribute"):
                        st.session_state.custom_attrs.pop(idx)
                        st.rerun()

        # Custom attribute builder
        st.markdown("**Add a custom attribute**")
        custom_name = st.text_input("Attribute name", placeholder="patient_priority", key="custom_name")
        custom_type = st.selectbox("Type", ["integer", "real", "location", "array_primitives", "array_locations"], key="custom_type")
        custom_description = st.text_area("Description", placeholder="What does this attribute represent?", key="custom_desc")

        custom_fields = {}

        if custom_type in ["integer", "real"]:
            col1, col2 = st.columns(2)
            with col1:
                custom_fields["use_expression"] = st.checkbox("Use expression instead of PDF", help="Define value as formula", key="use_expr")
            with col2:
                if custom_type == "integer":
                    custom_unit = st.selectbox("Unit", ["", "time_unit", "length_unit"], key="custom_unit")
                    if custom_unit:
                        custom_fields["unit"] = custom_unit
                        custom_fields["unit_value"] = st.selectbox("Value", ["s", "m", "km"], key="unit_val")
                else:
                    custom_unit = st.selectbox("Unit", ["", "speed_unit"], key="custom_unit")
                    if custom_unit:
                        custom_fields["unit"] = custom_unit
                        custom_fields["unit_value"] = st.selectbox("Value", ["mps", "kmh"], key="unit_val")

            if custom_fields["use_expression"]:
                custom_fields["expression"] = st.text_input("Expression", placeholder="drivingDuration * 2", key="custom_expr")
            else:
                custom_fields["distribution"] = st.selectbox("Distribution", ["uniform", "normal"], key="dist_type")
                col1, col2 = st.columns(2)
                with col1:
                    custom_fields["loc"] = st.number_input("Location (loc)", value=0.0, key="loc_val")
                with col2:
                    custom_fields["scale"] = st.number_input("Scale", value=1.0, key="scale_val")

        elif custom_type == "location":
            st.info("Location attributes are automatically generated from the network")

        elif custom_type == "array_primitives":
            custom_fields["expression"] = st.text_input("Expression", placeholder="stops(origin)", key="custom_expr_arr")

        elif custom_type == "array_locations":
            custom_fields["n_locations"] = st.number_input("Number of locations (N)", min_value=1, value=2, key="n_locs")
            custom_fields["method"] = st.selectbox("Generation method", ["random", "clustered"], key="gen_method")

        if st.button("Add attribute", key="add_custom_btn"):
            if custom_name:
                st.session_state.custom_attrs.append(
                    custom_attribute_entry(custom_name, custom_type, custom_description, **custom_fields)
                )
                st.success(f"Added {custom_name}")
                st.rerun()
            else:
                st.error("Enter an attribute name")
    
    # Process form submission
    if submitted:
            settings = InstanceSettings(
                problem_type=problem_type,
                network=place_name,
                num_requests=num_requests,
                start_time=start_time,
                end_time=end_time,
                selected_attributes=selected_attrs,
                custom_attribute_templates=[attr["template"] for attr in st.session_state.custom_attrs],
                output_name=output_name,
                replicate_num=replicate_num,
                vehicle_speed=vehicle_speed,
                walk_speed=walk_speed,
                max_walking_distance=max_walking_distance,
                dynamism=dynamism,
                max_delay=max_delay,
                reaction_time=reaction_time,
                use_travel_time=use_travel_time,
                compute_zone_probabilities=compute_zone_probabilities,
            )
            config = build_instance_config(settings)
            config_name = config_filename(settings)
            try:
                config_path = save_config(config, config_name)
            except ValueError as error:
                st.error(str(error))
                st.stop()
            
            st.success(f"Configuration saved as {config_name}")
            
            # Show configuration
            with st.expander("Configuration JSON"):
                st.json(config)
            
            try:
                job, position = job_queue.submit_generate(config_path, configuration=config)
                st.success(f"Added to the queue (position {position})")
                st.info("Follow progress on the Queue page and download results from Instances.")
            except Exception as e:
                st.error(f"Could not add instance to the queue: {e}")
                st.exception(e)

elif page == "Instances":
    st.title("Instances")
    
    instance_folders = find_instance_folders()
    
    if not instance_folders:
        st.info("No instances yet. Generate one on the New instance page.")
    else:
        # Show instance info
        count = len(instance_folders)
        st.caption(f"{count} instance{'s' if count != 1 else ''} in this folder")

        # Format instance display with additional info
        def format_instance(inst):
            status = "with requests" if inst['has_requests'] else "network only"
            files = f"{inst['csv_count']} file{'s' if inst['csv_count'] != 1 else ''}"
            return f"{inst['name']} · {files} · {status}"

        selected_idx = st.selectbox(
            "Instance",
            options=range(len(instance_folders)),
            format_func=lambda i: format_instance(instance_folders[i])
        )
        
        selected_instance_info = instance_folders[selected_idx]
        selected_instance = selected_instance_info['name']
        selected_instance_path = selected_instance_info['path']
        
        if selected_instance:
            st.subheader(selected_instance)
            
            # Create tabs for different views
            tab1, tab2, tab3, tab4 = st.tabs(["Data", "Map", "Heatmap", "Files"])
            
            csv_format_folder = os.path.join(selected_instance_path, "csv_format")
            
            with tab1:
                
                # Check for network data files in csv folder
                csv_folder = os.path.join(selected_instance_path, "csv")
                network_files = find_network_files(csv_folder)
                
                # Show network data overview if available
                if network_files:
                    st.markdown("#### Network data")
                    cols = st.columns(len(network_files))
                    for idx, (name, filepath) in enumerate(network_files.items()):
                        with cols[idx]:
                            try:
                                df_net = pd.read_csv(filepath)
                                st.metric(name, len(df_net))
                                with st.expander(name):
                                    st.dataframe(df_net.head(10), use_container_width=True)
                            except:
                                st.metric(name, "Error")
                    st.divider()

                # Only show CSV files, not subdirectories
                csv_files_to_preview = list_csv_files(csv_format_folder)
                
                if csv_files_to_preview:
                    selected_csv = st.selectbox("File", csv_files_to_preview)
                    
                    if selected_csv:
                        try:
                            df = pd.read_csv(os.path.join(csv_format_folder, selected_csv))
                            st.dataframe(df.head(20), use_container_width=True)
                            
                            # Show basic stats
                            st.markdown("#### Summary")
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Rows", len(df))
                            with col2:
                                st.metric("Columns", len(df.columns))
                            with col3:
                                st.metric("Size", f"{os.path.getsize(os.path.join(csv_format_folder, selected_csv)) / 1024:.1f} KB")
                            
                            # Download button
                            csv_data = df.to_csv(index=False).encode('utf-8')
                            st.download_button(
                                label="Download CSV",
                                data=csv_data,
                                file_name=selected_csv,
                                mime="text/csv"
                            )
                            
                        except Exception as e:
                            st.error(f"Error loading file: {str(e)}")
            
            with tab2:
                # Look for requests file in csv_format folder only
                requests_files = list_request_files(csv_format_folder)
                
                if requests_files:
                    # If multiple request files, let user choose
                    if len(requests_files) > 1:
                        selected_request_file = st.selectbox("Request file", requests_files)
                    else:
                        selected_request_file = requests_files[0]
                    
                    requests_file = os.path.join(csv_format_folder, selected_request_file)
                    
                    try:
                        requests_df = pd.read_csv(requests_file)
                        
                        # Parse coordinates if they're in string format
                        requests_df = prepare_requests_for_map(requests_df)
                        
                        # Check for required columns
                        required_cols = REQUEST_COLUMNS
                        if has_request_columns(requests_df):
                            
                            # Map options
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                show_lines = st.checkbox("Origin to destination lines", value=True)
                            with col2:
                                show_stations = st.checkbox("Bus stations", value=False)
                            with col3:
                                show_hospitals = st.checkbox("Hospitals", value=False)
                            
                            # Load bus stations if available (from network data in csv folder)
                            bus_stations_df = None
                            hospitals_df = None
                            
                            if show_stations:
                                try:
                                    bus_stations_df = load_network_csv(selected_instance_path, "station")
                                except Exception as e:
                                    st.warning(f"Could not load bus stations: {e}")
                            
                            # Load hospitals if available
                            if show_hospitals:
                                try:
                                    hospitals_df = load_network_csv(selected_instance_path, "hospital")
                                except Exception as e:
                                    st.warning(f"Could not load hospitals: {e}")
                            
                            # Create and display map
                            with st.spinner("Loading map"):
                                map_obj = create_request_map(
                                    requests_df, 
                                    bus_stations_df=bus_stations_df,
                                    hospitals_df=hospitals_df,
                                    show_lines=show_lines
                                )
                                st_folium(map_obj, width=800, height=600)
                            
                            # Show statistics
                            st.markdown("#### Summary")
                            for col, (label, value) in zip(st.columns(3), request_statistics(requests_df)):
                                col.metric(label, value)
                        else:
                            st.error(f"Requests file missing required columns: {required_cols}")
                            st.info(f"Available columns: {list(requests_df.columns)}")
                            
                    except Exception as e:
                        st.error(f"Error loading map: {str(e)}")
                        with st.expander("Show error details"):
                            st.exception(e)
                else:
                    st.warning("No requests file in this instance")
                    st.info("""
This instance holds network data (roads, bus stations, POIs) but no passenger requests yet.
To add requests, open New instance, choose `{}` and generate.

Files in csv_format:
""".format(selected_instance))
                    if os.path.exists(csv_format_folder):
                        for f in sorted(os.listdir(csv_format_folder)):
                            if os.path.isfile(os.path.join(csv_format_folder, f)):
                                st.text(f)
            
            with tab3:
                # Look for requests file in csv_format folder only
                requests_files = list_request_files(csv_format_folder)
                
                if requests_files:
                    # If multiple request files, let user choose
                    if len(requests_files) > 1:
                        selected_request_file = st.selectbox("Request file", requests_files, key="heatmap_file")
                    else:
                        selected_request_file = requests_files[0]
                    
                    try:
                        requests_df = pd.read_csv(os.path.join(csv_format_folder, selected_request_file))
                        
                        # Parse coordinates if they're in string format
                        requests_df = prepare_requests_for_map(requests_df)
                        
                        required_cols = REQUEST_COLUMNS
                        if has_request_columns(requests_df):
                            
                            heatmap_type = st.radio(
                                "Density of",
                                options=['origins', 'destinations', 'both'],
                                horizontal=True
                            )
                            
                            with st.spinner("Building heatmap"):
                                heatmap_obj = create_heatmap(requests_df, layer_type=heatmap_type)
                                st_folium(heatmap_obj, width=800, height=600)
                        else:
                            st.error(f"Requests file missing required columns: {required_cols}")
                            st.info(f"Available columns: {list(requests_df.columns)}")
                                
                    except Exception as e:
                        st.error(f"Error creating heatmap: {str(e)}")
                        with st.expander("Show error details"):
                            st.exception(e)
                else:
                    st.warning("No requests file in this instance")
                    st.info("A heatmap needs passenger requests. Generate an instance with requests on the New instance page.")
            
            with tab4:
                # Show folder structure
                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("#### Instance files")
                    st.caption("csv_format")
                    if os.path.exists(csv_format_folder):
                        st.dataframe(
                            [
                                {
                                    "File": file,
                                    "Size": f"{os.path.getsize(os.path.join(csv_format_folder, file)) / 1024:.1f} KB",
                                }
                                for file in sorted(list_csv_files(csv_format_folder))
                            ],
                            hide_index=True,
                            use_container_width=True,
                        )

                with col2:
                    st.markdown("#### Other folders")
                    st.caption("Network data and other formats")
                    st.dataframe(
                        [
                            {"Folder": f"{subfolder}/", "Files": file_count}
                            for subfolder, file_count in other_instance_folders(selected_instance_path)
                        ],
                        hide_index=True,
                        use_container_width=True,
                    )

                # Add download button
                st.divider()
                try:
                    zip_data = create_zip_bytes(selected_instance_path)
                    st.download_button(
                        label="Download all files (ZIP)",
                        data=zip_data,
                        file_name=f"{selected_instance}_instance.zip",
                        mime="application/zip",
                        type="primary",
                    )
                    st.caption("Every format in one archive: CSV, JSON, GraphML, pickles and images")
                except Exception as e:
                    st.error(f"Could not prepare the download: {str(e)}")

elif page == "Documentation":
    st.title("Documentation")

    st.markdown("""
    This tool generates realistic on-demand transportation instances based on real-world network data from OpenStreetMap.
    
    ### Quick start
    
    1. **Open Networks** and download a network by place name or point and radius.
    2. **Open New instance** and select one of the built networks.
    3. **Configure instance parameters**, or keep the defaults.
    4. **Press Generate instance** to add a job, then follow it on **Queue**.

    ### Queue

    Network downloads and instance generations join one FIFO queue. One job runs
    at a time in a separate process, so you can keep using the app and batch work.
    Submission confirms **Added to the queue (position N)**.

    The **Queue** page refreshes every three seconds, showing status, duration,
    and the running job's live log. Expand a finished job to see its log and
    check the exit code for failures. **Cancel** removes queued work or stops
    the running process and its children; partial output files are left in place.
    **Clear finished** removes completed, failed, cancelled, and interrupted jobs
    and their logs/config snapshots, not generated outputs.

    Jobs and logs persist in `queue/` in the working directory. After an app
    restart, running jobs become **interrupted** and queued work stays paused
    until you press **Resume**. Otherwise new jobs run automatically.
    Download completed results from **Instances**.
    
    ### Key parameters
    
    - **Network**: Select a network already built on the Networks page.
    - **Vehicle speed**: Set for each instance; it does not change the saved network.
    - **Number of requests**: How many passenger requests to generate
    - **Time window**: When requests should occur
    - **Dynamism**: 0 = all requests known in advance, 1 = all arrive during operation
    - **Request distribution**:
        - `uniform`: Random distribution across network
        - `rank_model`: Based on POI density and trip patterns
    
    ### Generated files
    
    The tool creates several output files:
    
    - **CSV files**: Bus stations, zones, requests, travel time matrix
    - **Network files**: GraphML format for network visualization
    - **Pickle files**: Python objects for further processing
    - **Images**: Network visualizations
    
    ### What gets downloaded
    
    - Road network (walk + drive)
    - Bus stations (transit stops)
    - Schools
    - Points of Interest (POIs): shops, restaurants, offices, etc.
    
    ### Troubleshooting
    
    - **Generation takes too long**: Reduce number of requests or bus stations
    - **Out of memory**: Use smaller area or fewer zones
    - **No networks listed**: Download a network from the Networks page first.
    
    ### Requirements
    
    Install required packages:
    ```bash
    pip install streamlit osmnx networkx pandas numpy shapely
    ```
    
    ### Running the app

    ```bash
    reqreate app
    ```

    From a repository checkout, `streamlit run app.py` works too.
    
    ### Citation
    
    If you use this tool in research, please cite the REQreate framework.
    """)
    
# Footer
st.sidebar.caption(f"reqreate {__version__}")
