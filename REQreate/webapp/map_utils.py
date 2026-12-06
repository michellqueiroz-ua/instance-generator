"""
Map visualization utilities for REQreate
"""
import folium
from folium import plugins
import pandas as pd

# Origins are filled accent dots, destinations open rings: the same route
# mark as the app's wordmark. Everything else on the map stays neutral.
ACCENT = "#0f766e"
INK = "#171717"
INK_SECONDARY = "#525252"
NEGATIVE = "#dc2626"


def create_request_map(requests_df, network_graph=None, bus_stations_df=None, hospitals_df=None, show_lines=True):
    """
    Create an interactive map showing request distribution
    
    Args:
        requests_df: DataFrame with columns ['origin_lat', 'origin_lon', 'dest_lat', 'dest_lon']
        network_graph: Optional OSMnx graph to show network
        bus_stations_df: Optional DataFrame with bus station locations
        hospitals_df: Optional DataFrame with hospital locations
        show_lines: Whether to draw lines between origins and destinations
    
    Returns:
        folium.Map object
    """
    
    # Calculate map center
    all_lats = list(requests_df['origin_lat']) + list(requests_df['dest_lat'])
    all_lons = list(requests_df['origin_lon']) + list(requests_df['dest_lon'])
    center_lat = sum(all_lats) / len(all_lats)
    center_lon = sum(all_lons) / len(all_lons)
    
    # Create base map
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=13,
        tiles='OpenStreetMap'
    )
    
    # Add layer control
    origin_layer = folium.FeatureGroup(name='Origins')
    dest_layer = folium.FeatureGroup(name='Destinations')
    line_layer = folium.FeatureGroup(name='Request paths')
    
    # Add bus stations if provided (using simple CircleMarkers for faster loading)
    if bus_stations_df is not None and len(bus_stations_df) > 0:
        bus_layer = folium.FeatureGroup(name='Bus stations', show=True)
        for idx, station in bus_stations_df.iterrows():
            folium.Marker(
                location=[station['lat'], station['lon']],
                icon=folium.DivIcon(html=f'''
                    <div style="width: 8px; height: 8px; background: {INK_SECONDARY};
                                border: 1.5px solid white; border-radius: 2px;"></div>
                '''),
                popup=f"Station {station.get('station_id', idx)}",
                tooltip="Bus station"
            ).add_to(bus_layer)
        bus_layer.add_to(m)
    
    # Add hospitals if provided
    if hospitals_df is not None and len(hospitals_df) > 0:
        hospital_layer = folium.FeatureGroup(name='Hospitals', show=True)
        for idx, hospital in hospitals_df.iterrows():
            folium.Marker(
                location=[hospital['lat'], hospital['lon']],
                icon=folium.DivIcon(html=f'''
                    <div style="font: 500 18px/1 sans-serif; color: {NEGATIVE};
                                text-shadow: 0 0 2px white, 0 0 2px white;">✚</div>
                '''),
                popup=folium.Popup(
                    f"<b>{hospital.get('hospital_name', 'Hospital')}</b><br>"
                    f"Type: {hospital.get('amenity_type', 'N/A')}",
                    max_width=200
                ),
                tooltip=f"{hospital.get('hospital_name', 'Hospital')}"
            ).add_to(hospital_layer)
        hospital_layer.add_to(m)
    
    # Add request origins and destinations
    for idx, row in requests_df.iterrows():
        # Origin marker (green)
        folium.CircleMarker(
            location=[row['origin_lat'], row['origin_lon']],
            radius=5,
            color='white',
            weight=1.5,
            fill=True,
            fillColor=ACCENT,
            fillOpacity=1,
            popup=folium.Popup(
                f"<b>Request {idx}</b><br>"
                f"Origin<br>"
                f"Time: {row.get('earliest_start', row.get('pickup_from', 'N/A'))}",
                max_width=200
            ),
            tooltip=f"Request {idx} origin"
        ).add_to(origin_layer)
        
        # Destination marker (red)
        folium.CircleMarker(
            location=[row['dest_lat'], row['dest_lon']],
            radius=5,
            color=INK,
            weight=2,
            fill=True,
            fillColor='white',
            fillOpacity=1,
            popup=folium.Popup(
                f"<b>Request {idx}</b><br>"
                f"Destination<br>"
                f"Latest arrival: {row.get('latest_end', row.get('dropoff_to', 'N/A'))}",
                max_width=200
            ),
            tooltip=f"Request {idx} destination"
        ).add_to(dest_layer)
        
        # Draw line between origin and destination
        if show_lines:
            folium.PolyLine(
                locations=[
                    [row['origin_lat'], row['origin_lon']],
                    [row['dest_lat'], row['dest_lon']]
                ],
                color=INK,
                weight=1.5,
                opacity=0.25,
                popup=f"Request {idx}"
            ).add_to(line_layer)
    
    # Add layers to map
    origin_layer.add_to(m)
    dest_layer.add_to(m)
    if show_lines:
        line_layer.add_to(m)
    
    # Add layer control
    folium.LayerControl().add_to(m)
    
    # Add fullscreen button
    plugins.Fullscreen().add_to(m)
    
    # Add measure control
    plugins.MeasureControl(position='topleft').add_to(m)
    
    return m


def create_heatmap(requests_df, layer_type='origins'):
    """
    Create a heatmap of request density
    
    Args:
        requests_df: DataFrame with request locations
        layer_type: 'origins', 'destinations', or 'both'
    """
    
    center_lat = requests_df['origin_lat'].mean()
    center_lon = requests_df['origin_lon'].mean()
    
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=13,
        tiles='OpenStreetMap'
    )
    
    heat_data = []
    
    if layer_type in ['origins', 'both']:
        heat_data.extend(
            [[row['origin_lat'], row['origin_lon']] 
             for _, row in requests_df.iterrows()]
        )
    
    if layer_type in ['destinations', 'both']:
        heat_data.extend(
            [[row['dest_lat'], row['dest_lon']] 
             for _, row in requests_df.iterrows()]
        )
    
    # One hue, light to deep, so density reads as more of the same colour.
    plugins.HeatMap(heat_data, radius=15, gradient={
        0.2: "#99f6e4", 0.5: "#14b8a6", 0.8: ACCENT, 1.0: "#134e4a",
    }).add_to(m)
    
    return m
