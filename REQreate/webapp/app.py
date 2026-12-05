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
    page_title="REQreate - Instance Generator",
    page_icon="🚌",
    layout="wide"
)

# Title and description
st.title("🚌 REQreate Instance Generator")
st.markdown("""
Generate realistic on-demand transportation instances based on real-world network data.
This tool downloads OpenStreetMap data and creates synthetic passenger requests for your specified location.
""")

job_queue = get_job_queue(str(Path.cwd().resolve()))

# Sidebar for navigation
page = st.sidebar.radio(
    "Navigation",
    ["Create New Instance", "Networks", "Queue", "View Existing Instances", "Documentation"],
)

if page == "Queue":
    st.header("Queue")

    @st.fragment(run_every="3s")
    def show_queue():
        if job_queue.paused:
            st.info("Saved jobs are paused after restart. Press Resume to run them.")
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
            duration = f"{(end - datetime.fromisoformat(started)).total_seconds():.0f}s" if started else "—"
            rows.append({
                "Job": job["id"][:8],
                "Type": job["type"],
                "Network/config": parameters.get("place") or (
                    f'{parameters.get("network", "")} / {Path(parameters["config"]).name}'
                ),
                "Status": job["status"],
                "Created": job["created"],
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
                st.subheader(f'Live log: {job["id"][:8]}')
                st.code(job_queue.tail(job["id"]) or "Waiting for output…", language=None)
            elif job["status"] in {"failed", "done", "cancelled", "interrupted"}:
                with st.expander(f'Log: {job["type"]} {job["id"][:8]} ({job["status"]})'):
                    st.code(job_queue.tail(job["id"]) or "No output.", language=None)

    show_queue()

elif page == "Networks":
    st.header("Networks")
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
            placeholder="e.g., Maastricht, Netherlands",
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
        build_submitted = st.form_submit_button("Download network")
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
            st.markdown(f"**Matches for '{query}'**")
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

elif page == "Create New Instance":
    st.header("Create New Instance")
    built_networks = list_networks()
    if not built_networks:
        st.info("No networks yet: download one on the Networks page")
        st.stop()
    network_options = [network["name"] for network in built_networks]
    
    # Problem Type Selection - OUTSIDE FORM for immediate updates
    st.subheader("🎯 Problem Type")
    problem_type = st.selectbox(
        "Select Problem Type",
        ["DARP", "ODBRP", "Patient Transport"],
        help="DARP: Origin/Destination coordinates (general ride-sharing). ODBRP: Bus stops origin/destination (bus-based systems). Patient Transport: Non-urgent medical transportation with hospital destinations"
    )
    
    # Show info for Patient Transport
    if problem_type == "Patient Transport":
        st.info("""
        🏥 **Patient Transport Mode**
        
        This mode generates instances for non-urgent medical transportation:
        - **Origins**: Random locations (patient homes)
        - **Destinations**: Hospital/clinic locations from OpenStreetMap
        - **Time Windows**: Flexible pickup windows with appointment deadlines
        - **Ride Constraints**: Max ride time (150% of direct time), max daily ride time
        - **Service Time**: Longer service duration for patient assistance (3-5 minutes)
        
        ⚠️ Requires hospital data in network. Run: `python add_hospitals_to_existing_network.py "Location"`
        """)
    
    available_attrs = get_attributes_for_problem(problem_type)
    required_attrs = get_required_attributes(problem_type)
    attr_options = list(available_attrs.keys())

    # The essentials come first, with the Generate button straight after them.
    # Everything else has a sensible default and sits in collapsed sections
    # below; widgets after the submit button still belong to the form, so
    # changes made there are applied when Generate Instance is pressed.
    with st.form("instance_form", enter_to_submit=False):
        st.subheader("📍 Instance")
        col1, col2 = st.columns(2)

        with col1:
            place_name = st.selectbox(
                "Built Network",
                network_options,
                help="Choose a network built on the Networks page",
            )
            num_requests = st.number_input("Number of Requests", min_value=1, value=10, help="Total passenger requests to generate")

        with col2:
            start_time = st.time_input("Start Time", value=pd.to_datetime("07:00").time(), help="Earliest request arrival time")
            end_time = st.time_input("End Time", value=pd.to_datetime("08:00").time(), help="Latest request arrival time")

        submitted = st.form_submit_button("🚀 Generate Instance", use_container_width=True)
        st.caption("Everything else uses default values. Open the sections below to change them.")

        with st.expander("📁 Output and replicates"):
            col1, col2 = st.columns(2)
            with col1:
                output_name = st.text_input(
                    "Output Folder Name",
                    value="",
                    placeholder="Defaults to the network name",
                    key="output_name",
                    help="Name for the output folder (defaults to network name)"
                )
            with col2:
                replicate_num = st.number_input("Replicate Number", min_value=0, value=1, help="Generate multiple instances with same configuration (used as random seed)")

        with st.expander("🚍 Vehicle and walking"):
            col1, col2 = st.columns(2)
            with col1:
                vehicle_speed = st.number_input("Vehicle Speed (km/h)", min_value=5.0, value=20.0, step=5.0, help="Average vehicle speed for travel time calculations")
                max_walking_distance = st.number_input("Max Walking Distance (m)", min_value=100, value=1000, step=100, help="Maximum distance passengers can walk to/from bus stops")
            with col2:
                walk_speed = st.number_input("Walking Speed (km/h)", min_value=1.0, value=5.0, step=0.5, help="Average walking speed for passengers")
            st.caption("ℹ️ Note: Bus stations, schools, and hospitals are automatically retrieved from OpenStreetMap")

        with st.expander("⚙️ Advanced settings"):
            col1, col2 = st.columns(2)
            with col1:
                dynamism = st.slider("Dynamism", min_value=0.0, max_value=1.0, value=0.0, step=0.1,
                                   help="Fraction of requests that arrive dynamically during operation. 0 = all requests known in advance (static), 1 = all requests arrive in real-time (dynamic)")
                max_delay = st.number_input("Max Delay (seconds)", min_value=0, value=600,
                                           help="Maximum ride time increase allowed (compared to direct trip). Represents passenger tolerance for detours")
            with col2:
                reaction_time = st.number_input("Reaction Time / Urgency (seconds)", min_value=0, value=120,
                                               help="Time between request arrival and desired pickup. Lower values = more urgent requests")
                request_distribution = st.selectbox(
                    "Request Distribution",
                    ["uniform", "rank_model"],
                    help="How to distribute requests spatially: uniform = random across network, rank_model = based on POI density"
                )
            use_travel_time = st.checkbox("Use Travel Time Matrix", value=True,
                                        help="Use precomputed travel times (recommended for accuracy)")
            compute_zone_probabilities = st.checkbox(
                "Compute zone travel probabilities", value=False,
                help="Downloads points of interest from OpenStreetMap (can add tens of minutes "
                     "for a large city) and writes zone ranks and travel probabilities between "
                     "zones to the csv folder. Not needed for uniform request generation.")

    # Attribute selection stays outside the form so it updates immediately.
    with st.expander(f"📋 Request attributes ({problem_type})"):
        selected_attrs = st.multiselect(
            "Select attributes to include:",
            options=attr_options,
            default=required_attrs.copy(),
            help="Select which attributes to include in your instance. Required attributes are pre-selected.",
            key=f"selected_attrs_{problem_type}"
        )
        if st.checkbox("Show attribute descriptions", key=f"show_attr_descriptions_{problem_type}"):
            for attr_name in attr_options:
                attr_info = available_attrs[attr_name]
                required_badge = "⭐ **Required**" if attr_name in required_attrs else "○ Optional"
                st.markdown(f"**{attr_name}** - {required_badge}")
                st.caption(attr_info['description'])

    # Validate that all required attributes are selected
    missing_required = [attr for attr in required_attrs if attr not in selected_attrs]
    if missing_required:
        st.error(f"❌ Missing required attributes: {', '.join(missing_required)}")

    # Initialize session state for custom attributes
    if 'custom_attrs' not in st.session_state:
        st.session_state.custom_attrs = []

    custom_label = "➕ Custom attributes"
    if st.session_state.custom_attrs:
        custom_label += f" ({len(st.session_state.custom_attrs)} added)"
    with st.expander(custom_label):
        # Show existing custom attributes
        if st.session_state.custom_attrs:
            st.markdown("**Current Custom Attributes:**")
            for idx, attr in enumerate(st.session_state.custom_attrs):
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.code(f"{attr['name']} ({attr['type']})", language="text")
                with col2:
                    if st.button("❌", key=f"remove_{idx}", help="Remove this attribute"):
                        st.session_state.custom_attrs.pop(idx)
                        st.rerun()

        # Custom attribute builder
        st.markdown("**Add a custom attribute**")
        custom_name = st.text_input("Attribute Name", placeholder="e.g., patient_priority", key="custom_name")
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
                custom_fields["expression"] = st.text_input("Expression", placeholder="e.g., drivingDuration * 2", key="custom_expr")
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
            custom_fields["expression"] = st.text_input("Expression", placeholder="e.g., stops(origin)", key="custom_expr_arr")

        elif custom_type == "array_locations":
            custom_fields["n_locations"] = st.number_input("Number of locations (N)", min_value=1, value=2, key="n_locs")
            custom_fields["method"] = st.selectbox("Generation method", ["random", "clustered"], key="gen_method")

        if st.button("➕ Add Attribute", type="primary", key="add_custom_btn"):
            if custom_name:
                st.session_state.custom_attrs.append(
                    custom_attribute_entry(custom_name, custom_type, custom_description, **custom_fields)
                )
                st.success(f"✅ Added: {custom_name}")
                st.rerun()
            else:
                st.error("Please enter an attribute name")
    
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
            
            st.success(f"✅ Configuration created: {config_name}")
            
            # Show configuration
            with st.expander("View Configuration JSON"):
                st.json(config)
            
            try:
                job, position = job_queue.submit_generate(config_path, configuration=config)
                st.success(f"Added to the queue (position {position})")
                st.info("Follow progress on the Queue page; download results from View Existing Instances.")
            except Exception as e:
                st.error(f"Could not add instance to the queue: {e}")
                st.exception(e)

elif page == "View Existing Instances":
    st.header("📂 Existing Instances")
    
    instance_folders = find_instance_folders()
    
    if not instance_folders:
        st.info("No instances found. Create your first instance using the 'Create New Instance' page!")
    else:
        # Show instance info
        st.markdown(f"Found **{len(instance_folders)}** instances")
        
        # Format instance display with additional info
        def format_instance(inst):
            status = "✅ Has requests" if inst['has_requests'] else "⚠️ Network only"
            return f"{inst['name']} - {inst['csv_count']} files ({status})"
        
        selected_idx = st.selectbox(
            "Select Instance",
            options=range(len(instance_folders)),
            format_func=lambda i: format_instance(instance_folders[i])
        )
        
        selected_instance_info = instance_folders[selected_idx]
        selected_instance = selected_instance_info['name']
        selected_instance_path = selected_instance_info['path']
        
        if selected_instance:
            st.subheader(f"Instance: {selected_instance}")
            
            # Create tabs for different views
            tab1, tab2, tab3, tab4 = st.tabs(["📋 Data Preview", "🗺️ Map View", "🔥 Heatmap", "📁 Files"])
            
            csv_format_folder = os.path.join(selected_instance_path, "csv_format")
            
            with tab1:
                # Preview CSV files
                st.markdown("### 👀 Preview Data")
                
                # Check for network data files in csv folder
                csv_folder = os.path.join(selected_instance_path, "csv")
                network_files = find_network_files(csv_folder)
                
                # Show network data overview if available
                if network_files:
                    st.markdown("#### 🌐 Network Data")
                    cols = st.columns(len(network_files))
                    for idx, (name, filepath) in enumerate(network_files.items()):
                        with cols[idx]:
                            try:
                                df_net = pd.read_csv(filepath)
                                st.metric(name, len(df_net))
                                with st.expander(f"View {name}"):
                                    st.dataframe(df_net.head(10), use_container_width=True)
                            except:
                                st.metric(name, "Error")
                    st.markdown("---")
                
                # Only show CSV files, not subdirectories
                csv_files_to_preview = list_csv_files(csv_format_folder)
                
                if csv_files_to_preview:
                    selected_csv = st.selectbox("Select file to preview", csv_files_to_preview)
                    
                    if selected_csv:
                        try:
                            df = pd.read_csv(os.path.join(csv_format_folder, selected_csv))
                            st.dataframe(df.head(20), use_container_width=True)
                            
                            # Show basic stats
                            st.markdown("#### Statistics")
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
                                label="📥 Download CSV",
                                data=csv_data,
                                file_name=selected_csv,
                                mime="text/csv"
                            )
                            
                        except Exception as e:
                            st.error(f"Error loading file: {str(e)}")
            
            with tab2:
                st.markdown("### 🗺️ Request Distribution Map")
                
                # Look for requests file in csv_format folder only
                requests_files = list_request_files(csv_format_folder)
                
                if requests_files:
                    # If multiple request files, let user choose
                    if len(requests_files) > 1:
                        selected_request_file = st.selectbox("Select request file:", requests_files)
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
                                show_lines = st.checkbox("Show connection lines", value=True)
                            with col2:
                                show_stations = st.checkbox("Show bus stations", value=False)
                            with col3:
                                show_hospitals = st.checkbox("Show hospitals", value=False)
                            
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
                            with st.spinner("Loading map..."):
                                map_obj = create_request_map(
                                    requests_df, 
                                    bus_stations_df=bus_stations_df,
                                    hospitals_df=hospitals_df,
                                    show_lines=show_lines
                                )
                                st_folium(map_obj, width=800, height=600)
                            
                            # Show statistics
                            st.markdown("### 📊 Request Statistics")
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
                    st.warning("⚠️ No requests file found in this instance.")
                    st.info("""
                    **Why is this happening?**
                    
                    This instance appears to contain only network data (roads, bus stations, POIs) but no passenger requests yet.
                    
                    **To generate requests:**
                    1. Go to "Create New Instance" page
                    2. Select this location: `{}`
                    3. Configure the number of requests and other parameters
                    4. Generate a new instance with requests
                    
                    **Available files in csv_format folder:**
                    """.format(selected_instance))
                    if os.path.exists(csv_format_folder):
                        for f in sorted(os.listdir(csv_format_folder)):
                            if os.path.isfile(os.path.join(csv_format_folder, f)):
                                st.text(f"  • {f}")
            
            with tab3:
                st.markdown("### 🔥 Request Density Heatmap")
                
                # Look for requests file in csv_format folder only
                requests_files = list_request_files(csv_format_folder)
                
                if requests_files:
                    # If multiple request files, let user choose
                    if len(requests_files) > 1:
                        selected_request_file = st.selectbox("Select request file for heatmap:", requests_files, key="heatmap_file")
                    else:
                        selected_request_file = requests_files[0]
                    
                    try:
                        requests_df = pd.read_csv(os.path.join(csv_format_folder, selected_request_file))
                        
                        # Parse coordinates if they're in string format
                        requests_df = prepare_requests_for_map(requests_df)
                        
                        required_cols = REQUEST_COLUMNS
                        if has_request_columns(requests_df):
                            
                            heatmap_type = st.radio(
                                "Show heatmap for:",
                                options=['origins', 'destinations', 'both'],
                                horizontal=True
                            )
                            
                            with st.spinner("Generating heatmap..."):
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
                    st.warning("⚠️ No requests file found in this instance.")
                    st.info("""
                    Heatmaps require passenger request data. This instance only contains network data.
                    
                    Generate a new instance with requests using the "Create New Instance" page.
                    """)
            
            with tab4:
                # Show folder structure
                st.markdown("### 📁 Available Files")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("#### 📊 Instance Files (csv_format)")
                    if os.path.exists(csv_format_folder):
                        for file in sorted(list_csv_files(csv_format_folder)):
                            file_path = os.path.join(csv_format_folder, file)
                            file_size = os.path.getsize(file_path) / 1024  # KB
                            st.text(f"📄 {file} ({file_size:.1f} KB)")
                
                with col2:
                    st.markdown("#### 🗂️ Other Files")
                    for subfolder, file_count in other_instance_folders(selected_instance_path):
                        st.text(f"📁 {subfolder}/ ({file_count} files)")
                
                # Add download button
                st.markdown("---")
                st.markdown("#### 📥 Download Instance")
                try:
                    zip_data = create_zip_bytes(selected_instance_path)
                    st.download_button(
                        label="💾 Download All Files (ZIP)",
                        data=zip_data,
                        file_name=f"{selected_instance}_instance.zip",
                        mime="application/zip",
                        use_container_width=True
                    )
                    st.info("📦 ZIP includes all formats: CSV, JSON, GraphML, pickles, and visualizations")
                except Exception as e:
                    st.error(f"⚠️ Could not prepare download: {str(e)}")

elif page == "Documentation":
    st.header("📚 Documentation")
    
    st.markdown("""
    ## REQreate Instance Generator
    
    This tool generates realistic on-demand transportation instances based on real-world network data from OpenStreetMap.
    
    ### Quick Start
    
    1. **Go to "Networks"** and download a network by place name or point and radius.
    2. **Go to "Create New Instance"** and select one of the built networks.
    3. **Configure instance parameters** (or use defaults).
    4. **Click "Generate Instance"** to add a job, then monitor it on **Queue**.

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
    Download completed results from **View Existing Instances**.
    
    ### Key Parameters
    
    - **Network**: Select a network already built on the Networks page.
    - **Vehicle speed**: Set for each instance; it does not change the saved network.
    - **Number of Requests**: How many passenger requests to generate
    - **Time Window**: When requests should occur
    - **Dynamism**: 0 = all requests known in advance, 1 = all arrive during operation
    - **Request Distribution**: 
        - `uniform`: Random distribution across network
        - `rank_model`: Based on POI density and trip patterns
    
    ### Generated Files
    
    The tool creates several output files:
    
    - **CSV files**: Bus stations, zones, requests, travel time matrix
    - **Network files**: GraphML format for network visualization
    - **Pickle files**: Python objects for further processing
    - **Images**: Network visualizations
    
    ### What Gets Downloaded?
    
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
    
    ### Running the App
    
    ```bash
    streamlit run app.py
    ```
    
    ### Citation
    
    If you use this tool in research, please cite the REQreate framework.
    """)
    
    st.markdown("---")
    st.markdown("Made with ❤️ using [Streamlit](https://streamlit.io)")

# Footer
st.sidebar.markdown("---")
st.sidebar.info("""
**REQreate Instance Generator**

Generate realistic on-demand transportation instances from real-world data.

Version 1.0
""")
