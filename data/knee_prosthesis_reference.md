# Smart Knee AI — Prosthetic Knee Engineering & Biomechanics Reference Document

## 1. How a Prosthetic Knee Functions (Core Biomechanics)
A prosthetic knee replaces the mechanical and stabilizing role of the biological knee joint for transfemoral (above-knee) amputees. It operates primarily as a sagittal-plane hinge whose safe anatomical flexion range is approximately 0° (full extension) to 110°–135° (deep sitting flexion), with typical level walking reaching roughly 55°–65° during swing. Every walking step depends on two coordinated phases:
- **Stance Phase (Weight-Bearing Stability):** From heel strike through mid-stance, the joint must remain stiff or apply high flexion resistance so the knee does not buckle under body weight, even on slight slopes or minor stumbles.
- **Swing Phase (Controlled Clearance):** From toe-off through leg swing, resistance drops so the lower shank and prosthetic foot flex cleanly to clear the ground, then decelerates smoothly (terminal swing damping) before full extension at the next heel strike.

## 2. Mechanical vs. Microprocessor vs. AI-Assisted Prosthetic Knees
- **Mechanical / Passive Knees (Pre-2006 & Entry Systems):** Use single-axis or polycentric (4-bar) linkages, springs, and constant-friction, pneumatic, or basic hydraulic cylinders. Polycentric geometry shortens the leg during swing and provides geometric stance stability, but resistance cannot adapt instantaneously to changing speeds or uneven terrain.
- **Microprocessor Knees (MPKs, ~2006 Baseline):** Add onboard microcontrollers, angle potentiometers, and shin load sensors to switch hydraulic or magnetorheological fluid valve resistance between stance and swing using rule-based thresholds.
- **Smart Knee AI Architecture (2026):** Combines time-series deep learning (`KneeAngleLSTM`, a 2-layer LSTM + fully connected network trained on `data/raw/gait.csv` with a 20-step temporal window) to predict the next joint angle, a gait-phase classifier (`detect_gait_phase`: Stance < 15° & velocity < 5°/step vs. Swing), and closed-loop PID motor actuation (`PIDController`, -12V to +12V bounds in `src/inference.py`).

## 3. Sensors, Telemetry & Actuation Control
Modern intelligent prosthetic knees rely on multimodal sensing rather than a single signal:
- **Joint Angle Encoders / Potentiometers:** Measure instantaneous knee flexion/extension angles in degrees.
- **Inertial Measurement Units (IMUs):** Gyroscopes and accelerometers track shank/thigh angular velocity and spatial orientation for gait-phase transitions and stumble detection.
- **Axial Load / Force Sensors:** Detect heel strike, body-weight transfer during stance, and toe-off unloading.
- **Surface EMG / Neuromuscular Interfaces (Research & Emerging Systems):** Measure residual thigh muscle electrical activity to infer user intent before limb motion completes.
- **PID Control Loop:** Compares the target/predicted angle with the real measured angle and adjusts motor voltage smoothly within safe hardware limits (-12V to +12V) to prevent abrupt mechanical shocks.

## 4. Stairs, Slopes, Terrain & Activity Modes
- **Stair & Slope Descent:** Requires controlled yielding resistance under body weight so the user can descend step-over-step rather than locking the knee straight.
- **Uneven Terrain & Stumble Recovery:** Rapidly increases stance damping if unexpected angular acceleration indicates a trip or misstep.
- **Activity Speed Modes:** Walking slower (Lente mode) prioritizes damping and stability for stairs and irregular ground; standard walking (Normale mode) balances energy efficiency and natural swing; brisk/light sports (Sport mode) increase swing responsiveness. Confirm high-impact or water activities against the specific prosthesis model's clinical rating.

## 5. Sockets, Suspension, Materials & Hardware Maintenance
- **Structural Frame:** Aerospace-grade aluminum, titanium, and carbon-fiber composites keep weight low while supporting cyclic body-weight loads.
- **Socket & Interface:** Comfort, alignment, and control depend heavily on a custom-fitted socket and silicone/gel liner (or surgical osseointegration in specialized cases). Poor socket fit causes gait asymmetry regardless of AI accuracy.
- **Power & Maintenance:** Battery autonomy, waterproofing (IP ratings), calibration, and actuator wear require scheduled inspection by a certified prosthetist or technician. Never alter clinical alignment or actuator tuning without professional supervision.

## 6. Timeline Perspective & Physical Limitations (2006 – 2026 – 2046)
- **2006 – Past:** Commercial knees transitioned from purely mechanical linkages to first-generation microprocessor hydraulic knees using fixed threshold rules, with no deep-learning angle prediction or patient mobile telemetry.
- **2026 – Present:** Sequential neural models like `KneeAngleLSTM` achieve tight short-horizon angle tracking on recorded gait trials (`RMSE = 0.7468°`, `R² = 0.9884` on test split), paired with monitoring dashboards and safety guardrails.
- **2046 – Future (Hypothetical & Uncertain):** Research explores lighter regenerative actuators, bidirectional peripheral nerve interfaces, and adaptive on-device edge AI—all remaining speculative until clinically validated.
- **Strict Boundaries:** A prosthetic knee cannot flex outside anatomical sagittal-plane limits, cannot perform impossible actions, cannot forecast exact angles 20 years ahead, and cannot guarantee zero mechanical failure or medical outcomes.
