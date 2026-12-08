
import streamlit as st
from PIL import Image
import numpy as np
from detection import process_image

# Page configuration
st.set_page_config(
    page_title="Car Colour Detection",
    page_icon="🚗",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.title {
    text-align: center;
    color: #17365D;
    font-size: 36px;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: #555;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)

# Application heading
st.markdown(
    '<div class="title">🚗 AI Traffic Monitoring System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Car Colour Detection and People Counting</div>',
    unsafe_allow_html=True
)

st.divider()

st.markdown("### Upload Traffic Image")

uploaded_file = st.file_uploader(
    "Choose a traffic image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    image_array = np.array(image)

    st.markdown("### Original Image Preview")

    st.image(
        image,
        caption="Uploaded Traffic Image",
        use_container_width=True
    )

    if st.button("🔍 Detect Vehicles and People",
                 type="primary",
                 use_container_width=True):

        with st.spinner("Analysing image... Please wait"):

            (
                output,
                car_count,
                person_count,
                blue_car_count,
                other_car_count,
                colour_counts
            ) = process_image(image_array)

        st.success("Detection completed successfully!")

        st.markdown("## Detection Results")

        # Display statistics
        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Cars", car_count)
        col2.metric("Blue Cars", blue_car_count)
        col3.metric("Other Cars", other_car_count)
        col4.metric("People", person_count)

        st.divider()

        st.markdown("### Processed Traffic Image")

        st.image(
            output,
            caption="Detected Cars and People",
            use_container_width=True
        )

        st.markdown("### Car Colour Statistics")

        if colour_counts:

            st.bar_chart(colour_counts)

        else:

            st.info("No cars detected in the uploaded image.")

        # Download processed image
        result_image = Image.fromarray(output)

        import io

        buffer = io.BytesIO()
        result_image.save(buffer, format="PNG")

        st.download_button(
            label="Download Processed Image",
            data=buffer.getvalue(),
            file_name="traffic_detection_result.png",
            mime="image/png",
            use_container_width=True
        )

st.divider()

st.markdown(
    "<center>AI-Based Vehicle Detection | Python + YOLOv8 + OpenCV</center>",
    unsafe_allow_html=True
)
