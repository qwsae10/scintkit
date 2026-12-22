# Processing description

This document describes how scintkit converts raw receiver files into the
products defined in [data_levels.md](data_levels.md). The steps are listed in
the order in which they are applied. Every threshold named here is a constant
in `scintkit/constants.py`.

## 1. Reading raw files

ScintPi 3 files are binary records with one record per satellite and receiver
epoch. Each record holds the carrier-to-noise density ratio, carrier phase,
and pseudorange of the receiver channels, together with the elevation and
azimuth of the satellite. The record layout depends on the firmware version in
the file name. Firmware v325, v326c, v326d, v326e, and v326f are read. Files from
other versions raise an `UnsupportedFirmware` error and are skipped. Readers
for them are tracked in the
[GitHub issues](https://github.com/qwsae10/scintkit/issues).

ScintPi 4 files are in Septentrio Binary Format. They are converted to text
with the Septentrio program `bin2asc` and then arranged in the same row layout.
ScintPi 4 records three channels at 50 Hz. Elevation and azimuth are taken from
the satellite visibility block of the file. Stations that do not log this
block have no elevation or azimuth.

## 2. Time

The receivers record GPS time. The time is converted to UTC by subtracting the
leap seconds stored in the file (18 s for all data since 2017).

ScintPi 3 stores the time of week as a 32-bit floating point number. The
resolution of this number decreases during the GPS week. After Saturday 01:38
it is 62.5 ms, which is coarser than the 50 ms sampling interval, and adjacent
epochs can receive the same time stamp. The records of one epoch are written
together, so the row order still separates the epochs. scintkit therefore
identifies receiver epochs from the row order and places them on the sampling
grid. When this reconstruction would move an epoch by more than 1 s, the
recorded time stamps are kept and a warning is logged.

The recorded time is the receiver's own time, which differs from GPS time by a
clock bias of up to about 25 ms that drifts and is reset by the receiver; the
measurements themselves are made at GPS-aligned epochs. When the bias and the
rounding together put time stamps more than 31 ms from the sampling grid,
consecutive epochs take consecutive grid times. Grid times are skipped where
consecutive time stamps jump by more than the rounding can explain (an outage,
whose length is then checked against the time stamps on either side) and where
the time stamps move ahead of the row order by whole sampling intervals and stay
there. A single time stamp that is rounded late therefore cannot delay the epochs
after it. An epoch left next to a gap more than the rounding away from its own
time stamp is moved to the slot that fits it. The time stamps alone cannot tell a clock bias of more than half a
sampling interval from a shift of one sample. The receiver clock bias is
therefore taken from the GPS pseudoranges in the same records, which carry it
multiplied by the speed of light: a geometric range computed from each
satellite's recorded elevation is subtracted, which gives the bias to about
2 ms. The bias is removed from the time stamps before the epochs are placed, so
neither a bias beyond half a sampling interval nor a clock reset is mistaken for
a shift or a missing epoch. Without pseudoranges the bias is taken to be smaller
than half a sampling interval and a warning is logged.

The sampling rate is detected from the data as the most common number of
samples per satellite and second. One ScintPi 4 receiver drops one of its 50
samples every second. Such data are processed at 50 Hz: the dropped sample is
interpolated for the phase filter, and it is not counted as missing in the
quality flags.

## 3. Signals and frequencies

For ScintPi 3, the signal on each channel was determined from the data. For a
tracked satellite, the ratio of the change in carrier phase to the change in
pseudorange equals the carrier frequency divided by the speed of light. This
ratio was measured in 26 files from 15 receivers recorded between 2021 and
2026. The measured frequencies agreed with the nominal frequencies to within
0.0034 MHz at the median. The assignment was the same for every firmware
version and station.

| Constellation | Channel 1 | Channel 2 |
|---|---|---|
| GPS | L1 C/A, 1575.42 MHz | L2C, 1227.60 MHz |
| Galileo | E1, 1575.42 MHz | E5b, 1207.14 MHz |
| BeiDou-2 | B1I, 1561.098 MHz | B2I, 1207.14 MHz |
| BeiDou-3 | B1I, 1561.098 MHz | None |
| GLONASS | L1, 1602 + 0.5625 k MHz | L2, 1246 + 0.4375 k MHz |
| QZSS | L1 C/A, 1575.42 MHz | L2C, 1227.60 MHz |
| SBAS | L1, 1575.42 MHz | None |

The GLONASS frequency channel number k of each satellite slot was measured in
the same files. The third channel of ScintPi 3 contains no measurements and is
dropped. GLONASS records without a slot number are also dropped.

A channel is treated as missing in a row when its carrier-to-noise density
ratio, carrier phase, or pseudorange is zero, or when the satellite does not
transmit a signal on that channel. A recorded pseudorange is the geometric
range plus the receiver clock bias times the speed of light. Geometric ranges
of GNSS satellites lie between about 17,100 km (Galileo E14 and E18, in
eccentric orbits, overhead at perigee; GLONASS overhead is 19,100 km) and
41,700 km (geostationary satellites at the horizon). ScintPi 3 clocks run from
about -29 to +21 ms before the receiver resets them, which moves every
pseudorange of an epoch by -8,700 to +6,300 km. The clock bias estimated from
the GPS pseudoranges (Section 2) is therefore subtracted before a pseudorange
is tested against 16,500 to 45,000 km, and a pseudorange outside that range is
set to missing. Where no clock bias is available, the test allows any bias up
to 50 ms, that is 1,500 to 60,000 km. Before December 2026 the limits were
18,000 to 45,000 km on the recorded value, which removed most pseudoranges of a
receiver whose clock was 15 ms or more behind and those of E14 and E18 near
perigee. Pseudoranges are stored as recorded, with the clock bias. The TEC uses
the difference of two pseudoranges of the same epoch, in which the clock bias
cancels.

For ScintPi 4, the signal names are provided by the receiver. Channels 1, 2,
and 3 hold L1 C/A, L2C, and L5 for GPS, E1, E5a, and E5b for Galileo, B1I, B3I,
and B2a for BeiDou, and L1, L2, and L3 for GLONASS.

## 4. Phase scintillation index

The carrier phase of each satellite is processed in four steps.

1. Cycle slips are detected as phase steps that differ from the 10 s running
   median of the phase rate by more than 1 rad at the L1 frequency. The
   threshold is scaled with the carrier frequency. The detected steps are
   removed.
2. The phase is filtered with a sixth-order Butterworth high-pass filter with a
   cutoff of 0.1 Hz.
3. The receiver clock is estimated at each epoch as the median, over all
   satellites above 10° elevation, of the detrended phase divided by the
   carrier frequency. This term is removed from every satellite. When a file
   contains no elevation, all satellites are used.
4. The phase scintillation index is the standard deviation of the result over
   each minute.

## 5. Amplitude scintillation index

The carrier-to-noise density ratio is converted from dB-Hz to linear units.
The amplitude scintillation index S4 is the standard deviation of this
quantity over each minute divided by its mean.

Three related quantities are provided. `s4_corrected` removes the contribution
of receiver noise following Van Dierendonck et al. (1993). `s4_detrended` is
computed after a centered 10 s moving average was removed from the
carrier-to-noise density ratio. `tau` is the decorrelation time, defined as
the first lag at which the normalized autocorrelation of the linear intensity
falls below 0.5. Samples are placed by their time, so gaps do not shorten the
lags. It requires at least 50 s of valid samples in the minute.

## 6. Total electron content

Slant TEC is computed for each pair of channels from the difference of the
carrier phases and from the difference of the pseudoranges. Each satellite
pass is divided into segments at gaps longer than 5 minutes. Within a segment,
discontinuities larger than 1 TECU are removed from the carrier-phase TEC. It
is then shifted so that its median equals the median of the pseudorange TEC. The
pseudorange TEC is stored without repair, because its noise often exceeds
1 TECU.

The TEC values include the differential code biases of the receiver and the
satellite. These biases are not removed, so the values are relative and can be
negative.

## 7. Signal classification

The features described in Section 5 of
[data_levels.md](data_levels.md) are computed at 20 Hz for each satellite and
minute in which both channels have more than 1190 samples and the S4 of
channel 1 exceeds 0.15. This is the selection that was used to train the
classifier. The bundled classifier labels the selected minutes that have an S4
of at least 0.2 on channel 1 and a valid TEC. The model file is
`src/scintkit/data/histgb_full_25features.joblib`.

Files sampled faster than 20 Hz (ScintPi 4 at 50 Hz) are resampled to 20 Hz
for the features only (`machine_learning/resample.py`). The C/N0 of each
channel, as linear power, and the TEC are resampled with a polyphase
anti-aliasing filter, one run of continuous samples at a time. A single
missing sample is filled linearly first, because one ScintPi 4 receiver drops
one of its 50 samples every second. The other lvl3 products are still computed
at the receiver rate. The metadata entry `ml_classification` then reads
`on (resampled from 50 Hz to 20 Hz)`. Files below 20 Hz are not classified.

When a file has no elevation (ScintPi 4 without the satellite visibility
block), the common-mode features use all satellites instead of those above
10°.

## 8. Known limitations

1. The high-pass filter is causal. It delays the phase and needs time to
   settle, which is why 180 s around every pass edge and gap are flagged.
2. GLONASS phase scintillation indices are always flagged.
3. TEC is not calibrated for code biases.
4. ScintPi 4 stations without the satellite visibility block have no elevation.
   Their receiver clock estimate and the common-mode classifier features
   include low-elevation satellites.
5. Some ScintPi 3 files contain more receiver epochs than the nominal sampling
   rate allows. The recorded time stamps are kept for these files.
6. The classifier was trained on 20 Hz ScintPi 3 data only. ScintPi 4 minutes
   are classified from resampled data. A minute that is divided between two
   files is not classified, which is one minute of every 15-minute ScintPi 4
   file.

## References

Van Dierendonck, A. J., Klobuchar, J., and Hua, Q. (1993). Ionospheric
scintillation monitoring using commercial single frequency C/A code receivers.
Proceedings of ION GPS-93, Salt Lake City, UT, 1333–1342.
