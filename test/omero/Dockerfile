# omero-server with the OME-Zarr pixel buffer, as in NL-BIOMERO/server/Dockerfile (without the BIOMERO scripts).
FROM maven:3.9-eclipse-temurin-11 AS zarr-deps
ARG OMERO_ZARR_PIXEL_BUFFER_VERSION=0.7.2
COPY zarr-pixel-buffer.pom.xml /build/pom.xml
RUN mvn -B -q -f /build/pom.xml dependency:copy-dependencies \
        -Domero.zarr.pixel.buffer.version=$OMERO_ZARR_PIXEL_BUFFER_VERSION \
        -DincludeScope=runtime -Dmdep.stripVersion=true -DoutputDirectory=/deps

FROM openmicroscopy/omero-server:5.6.18-1
ENV OMERO_DIST=/opt/omero/server/OMERO.server
COPY --from=zarr-deps --chown=omero-server:omero-server /deps /tmp/zarr-deps
RUN set -eu; \
    for jar in /tmp/zarr-deps/*.jar; do \
        name="$(basename "$jar" .jar)"; provided=false; \
        for existing in "$OMERO_DIST/lib/server/$name.jar" "$OMERO_DIST/lib/server/$name"-[0-9]*.jar; do \
            [ -f "$existing" ] || continue; \
            if [ "$name" = "omero-zarr-pixel-buffer" ]; then rm -f "$existing"; else provided=true; fi; \
        done; \
        if [ "$provided" = true ]; then echo "Skipping $name"; else cp "$jar" "$OMERO_DIST/lib/server/"; fi; \
    done && rm -rf /tmp/zarr-deps
