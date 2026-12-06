#include <Arduino.h>
#include <Wire.h>
#include <Preferences.h>
#include <math.h>
#include "policy_network.h"

// ================= Hardware Pins (StackForce ESP32-S3 SuperMini Kit) =================
static const int SERVO0_PIN = 5;  // Bottom servo (A0 / servo1_joint)
static const int SERVO1_PIN = 6;  // Top servo    (A1 / servo2_joint)

// ================= LEDC Servo PWM (50 Hz) =================
static const int PWM_FREQ_HZ = 50;
static const int PWM_RES_BITS = 14;
static const uint32_t PWM_PERIOD_US = 20000;
static const int SERVO0_CH = 0;
static const int SERVO1_CH = 1;

// ================= BMI160 Registers =================
static const uint8_t BMI160_REG_CHIP_ID   = 0x00;
static const uint8_t BMI160_CHIP_ID_VAL   = 0xD1;
static const uint8_t BMI160_REG_DATA_GYR  = 0x0C; // 12 bytes: GYR(6) + ACC(6)
static const uint8_t BMI160_REG_ACC_CONF  = 0x40;
static const uint8_t BMI160_REG_ACC_RANGE = 0x41;
static const uint8_t BMI160_REG_GYR_CONF  = 0x42;
static const uint8_t BMI160_REG_GYR_RANGE = 0x43;
static const uint8_t BMI160_REG_CMD       = 0x7E;

// +-4g (8192 LSB/g), +-500 dps (65.536 LSB/(deg/s))
static const float ACC_LSB_PER_G   = 8192.0f;
static const float GYR_LSB_PER_DPS = 65.536f;

// ================= Policy & State Machine Constants (matching robo03.ino) =================
static const float TARGET_DELTA_RAD            = 0.08f;
static const float TARGET_LIMIT_RAD            = 1.55f;
static const uint32_t GETUP_PERIOD_US          = 20000; // 50 Hz
static const uint32_t GETUP_TIMEOUT_MS         = 14000;
static const float GETUP_DONE_TILT_RAD         = 0.25f;
static const uint32_t GETUP_DONE_HOLD_MS       = 700;
static const float AUTO_FALL_TILT_RAD          = 0.75f;
static const uint32_t AUTO_FALL_HOLD_MS        = 300;
static const uint32_t AUTO_RESTART_COOLDOWN_MS = 1500;

// ================= Persistent Calibration Config =================
struct Config {
  int sdaPin = 8;         // Confirmed: GPIO8
  int sclPin = 7;         // Confirmed: GPIO7
  uint8_t imuAddr = 0x69; // Confirmed: 0x69
  int off0Us = 0;         // Center trim for servo 0 (us)
  int off1Us = 0;         // Center trim for servo 1 (us)
  int sign0 = -1;         // Matches robo03.ino & verified against A0
  int sign1 = -1;
  int spanUs = 1000;      // Half-span us for 90 deg (1000 => 500..2500 us)
  int imuYawDeg = 90;     // Confirmed: BMI160 +X = Body +Y => +90 deg Z rotation
  bool autoGetup = false; // Safe default until calibrated
};

Config cfg;
Preferences prefs;

// ================= Runtime State =================
enum RobotMode {
  MODE_IDLE,
  MODE_GETUP,
  MODE_GETUP_DONE,
  MODE_GETUP_ABORT,
};

RobotMode robotMode = MODE_IDLE;
bool imuReady = false;
bool streamImu = false;

float gyroBiasX = 0.0f, gyroBiasY = 0.0f, gyroBiasZ = 0.0f;
float rawAx = 0.0f, rawAy = 0.0f, rawAz = 1.0f;
float rawGx = 0.0f, rawGy = 0.0f, rawGz = 0.0f;

// 3D Mahony AHRS unit quaternion (body-to-world, same as MuJoCo)
float qw = 1.0f, qx = 0.0f, qy = 0.0f, qz = 0.0f;
float bodyRoll = 0.0f, bodyPitch = 0.0f;

float servo0TargetRad = 0.0f;
float servo1TargetRad = 0.0f;
float manual0Deg = 0.0f;
float manual1Deg = 0.0f;

uint32_t lastImuUs = 0;
uint32_t lastPolicyUs = 0;
uint32_t lastStreamMs = 0;
uint32_t getupStartMs = 0;
uint32_t uprightStartMs = 0;
uint32_t fallStartMs = 0;
uint32_t lastGetupEndMs = 0;

String cmdBuf;

static inline float clampf(float x, float lo, float hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}

// ================= Servo PWM Helpers =================
void servoInit() {
#if ESP_IDF_VERSION_MAJOR >= 5
  ledcAttach(SERVO0_PIN, PWM_FREQ_HZ, PWM_RES_BITS);
  ledcAttach(SERVO1_PIN, PWM_FREQ_HZ, PWM_RES_BITS);
#else
  ledcSetup(SERVO0_CH, PWM_FREQ_HZ, PWM_RES_BITS);
  ledcAttachPin(SERVO0_PIN, SERVO0_CH);
  ledcSetup(SERVO1_CH, PWM_FREQ_HZ, PWM_RES_BITS);
  ledcAttachPin(SERVO1_PIN, SERVO1_CH);
#endif
}

void writeServoUs(int idx, int us) {
  us = (int)clampf((float)us, 450.0f, 2550.0f);
  uint32_t maxDuty = (1u << PWM_RES_BITS) - 1u;
  uint32_t duty = (uint32_t)(((uint64_t)us * maxDuty) / PWM_PERIOD_US);
#if ESP_IDF_VERSION_MAJOR >= 5
  ledcWrite(idx == 0 ? SERVO0_PIN : SERVO1_PIN, duty);
#else
  ledcWrite(idx == 0 ? SERVO0_CH : SERVO1_CH, duty);
#endif
}

void writeServoTargetsRad(float t0, float t1) {
  t0 = clampf(t0, -1.5707963f, 1.5707963f);
  t1 = clampf(t1, -1.5707963f, 1.5707963f);
  float frac0 = (t0 / 1.5707963f) * (float)cfg.sign0;
  float frac1 = (t1 / 1.5707963f) * (float)cfg.sign1;
  int us0 = 1500 + cfg.off0Us + (int)roundf(frac0 * (float)cfg.spanUs);
  int us1 = 1500 + cfg.off1Us + (int)roundf(frac1 * (float)cfg.spanUs);
  writeServoUs(0, us0);
  writeServoUs(1, us1);
}

// ================= BMI160 Direct I2C Helpers =================
bool i2cReadBytes(uint8_t addr, uint8_t reg, uint8_t *buf, size_t len) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  size_t n = Wire.requestFrom((int)addr, (int)len, (int)true);
  if (n != len) return false;
  for (size_t i = 0; i < len; i++) buf[i] = Wire.read();
  return true;
}

bool i2cWriteByte(uint8_t addr, uint8_t reg, uint8_t val) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  Wire.write(val);
  return Wire.endTransmission(true) == 0;
}

bool probeBmi160OnPins(int sda, int scl, uint8_t &foundAddr) {
  Wire.end();
  if (!Wire.begin(sda, scl, 100000)) return false;
  Wire.setTimeOut(15);
  const uint8_t addrs[2] = {0x69, 0x68};
  for (int i = 0; i < 2; i++) {
    uint8_t id = 0;
    if (i2cReadBytes(addrs[i], BMI160_REG_CHIP_ID, &id, 1) && id == BMI160_CHIP_ID_VAL) {
      foundAddr = addrs[i];
      return true;
    }
  }
  return false;
}

bool initBmi160() {
  uint8_t addr = 0;
  if (!probeBmi160OnPins(cfg.sdaPin, cfg.sclPin, addr)) {
    imuReady = false;
    return false;
  }
  cfg.imuAddr = addr;
  Wire.setClock(400000);
  i2cWriteByte(cfg.imuAddr, BMI160_REG_CMD, 0xB6);
  delay(80);
  i2cWriteByte(cfg.imuAddr, BMI160_REG_CMD, 0x11);
  delay(15);
  i2cWriteByte(cfg.imuAddr, BMI160_REG_CMD, 0x15);
  delay(70);
  i2cWriteByte(cfg.imuAddr, BMI160_REG_ACC_CONF, 0x29);
  i2cWriteByte(cfg.imuAddr, BMI160_REG_ACC_RANGE, 0x05); // +-4g
  i2cWriteByte(cfg.imuAddr, BMI160_REG_GYR_CONF, 0x29);
  i2cWriteByte(cfg.imuAddr, BMI160_REG_GYR_RANGE, 0x02); // +-500 dps
  delay(15);

  imuReady = true;
  return true;
}

bool readBmi160Raw() {
  if (!imuReady) return false;
  uint8_t d[12];
  if (!i2cReadBytes(cfg.imuAddr, BMI160_REG_DATA_GYR, d, 12)) return false;
  int16_t gx = (int16_t)((d[1] << 8) | d[0]);
  int16_t gy = (int16_t)((d[3] << 8) | d[2]);
  int16_t gz = (int16_t)((d[5] << 8) | d[4]);
  int16_t ax = (int16_t)((d[7] << 8) | d[6]);
  int16_t ay = (int16_t)((d[9] << 8) | d[8]);
  int16_t az = (int16_t)((d[11] << 8) | d[10]);

  rawGx = (float)gx / GYR_LSB_PER_DPS;
  rawGy = (float)gy / GYR_LSB_PER_DPS;
  rawGz = (float)gz / GYR_LSB_PER_DPS;
  rawAx = (float)ax / ACC_LSB_PER_G;
  rawAy = (float)ay / ACC_LSB_PER_G;
  rawAz = (float)az / ACC_LSB_PER_G;
  return true;
}

// Rotate IMU vector into right-handed Robot Body frame (Z up)
void imuToBody(float ix, float iy, float iz, float &bx, float &by, float &bz) {
  bz = iz;
  switch (cfg.imuYawDeg) {
    case 90:   bx = -iy; by =  ix; break;
    case 180:  bx = -ix; by = -iy; break;
    case 270:  bx =  iy; by = -ix; break;
    default:   bx =  ix; by =  iy; break;
  }
}

void quatToRollPitch(float w, float x, float y, float z, float &r, float &p) {
  // Exact RL/robo1_env.py quat_to_roll_pitch() convention that policy_network.h was trained on
  float sinr_cosp = 2.0f * (w * x + y * z);
  float cosr_cosp = 1.0f - 2.0f * (x * x + y * y);
  r = atan2f(sinr_cosp, cosr_cosp);
  float sinp = clampf(2.0f * (w * y - z * x), -1.0f, 1.0f);
  p = asinf(sinp);
}

void initQuatFromAccel() {
  if (!readBmi160Raw()) return;
  float ax, ay, az;
  imuToBody(rawAx, rawAy, rawAz, ax, ay, az);
  float norm = sqrtf(ax * ax + ay * ay + az * az);
  if (norm < 0.1f) return;
  ax /= norm; ay /= norm; az /= norm;

  // Shortest-arc quaternion aligning body gravity vector (ax,ay,az) to world +Z (0,0,1)
  // i.e., R(q) * a_body = (0, 0, 1)
  // cross(a_body, (0,0,1)) = (ay, -ax, 0), dot = az
  if (az < -0.999f) {
    qw = 0.0f; qx = 1.0f; qy = 0.0f; qz = 0.0f;
  } else {
    float s = sqrtf(2.0f * (1.0f + az));
    qw = 0.5f * s;
    qx = ay / s;
    qy = -ax / s;
    qz = 0.0f;
    float qn = sqrtf(qw*qw + qx*qx + qy*qy + qz*qz);
    qw /= qn; qx /= qn; qy /= qn; qz /= qn;
  }
  quatToRollPitch(qw, qx, qy, qz, bodyRoll, bodyPitch);
}

void calibrateGyroBias() {
  if (!imuReady) return;
  float sx = 0, sy = 0, sz = 0;
  int cnt = 0;
  for (int i = 0; i < 80; i++) {
    if (readBmi160Raw()) {
      sx += rawGx; sy += rawGy; sz += rawGz;
      cnt++;
    }
    delay(4);
  }
  if (cnt > 0) {
    gyroBiasX = sx / cnt;
    gyroBiasY = sy / cnt;
    gyroBiasZ = sz / cnt;
  }
  initQuatFromAccel();
}

void updateImu() {
  if (!imuReady) return;
  uint32_t nowUs = micros();
  if (lastImuUs != 0 && (nowUs - lastImuUs) < 5000) return; // 200 Hz
  float dt = (lastImuUs == 0) ? 0.005f : (float)(nowUs - lastImuUs) * 1e-6f;
  lastImuUs = nowUs;
  if (dt > 0.1f) dt = 0.005f;

  if (!readBmi160Raw()) return;

  float ax, ay, az, gx, gy, gz;
  imuToBody(rawAx, rawAy, rawAz, ax, ay, az);
  imuToBody((rawGx - gyroBiasX) * DEG_TO_RAD,
            (rawGy - gyroBiasY) * DEG_TO_RAD,
            (rawGz - gyroBiasZ) * DEG_TO_RAD,
            gx, gy, gz);

  // 3D Mahony AHRS proportional correction using gravity direction
  float aNorm = sqrtf(ax * ax + ay * ay + az * az);
  if (aNorm > 0.2f && aNorm < 3.0f) {
    float invA = 1.0f / aNorm;
    ax *= invA; ay *= invA; az *= invA;

    // Predicted world +Z in body frame: R(q)^T * (0,0,1)
    float vx = 2.0f * (qx * qz - qw * qy);
    float vy = 2.0f * (qy * qz + qw * qx);
    float vz = qw * qw - qx * qx - qy * qy + qz * qz;

    // Error e = a_meas x v_pred
    float ex = ay * vz - az * vy;
    float ey = az * vx - ax * vz;
    float ez = ax * vy - ay * vx;

    const float Kp = 4.0f;
    gx += Kp * ex;
    gy += Kp * ey;
    gz += Kp * ez;
  }

  // Integrate quaternion: dq/dt = 0.5 * q * (0, gx, gy, gz)
  float dqw = 0.5f * (-qx * gx - qy * gy - qz * gz);
  float dqx = 0.5f * ( qw * gx + qy * gz - qz * gy);
  float dqy = 0.5f * ( qw * gy - qx * gz + qz * gx);
  float dqz = 0.5f * ( qw * gz + qx * gy - qy * gx);

  qw += dqw * dt;
  qx += dqx * dt;
  qy += dqy * dt;
  qz += dqz * dt;

  float qn = sqrtf(qw * qw + qx * qx + qy * qy + qz * qz);
  if (qn > 1e-6f) {
    qw /= qn; qx /= qn; qy /= qn; qz /= qn;
  }

  quatToRollPitch(qw, qx, qy, qz, bodyRoll, bodyPitch);
}

// ================= NVS Config Load / Save =================
void loadConfig() {
  prefs.begin("selfrising", true);
  cfg.sdaPin    = prefs.getInt("sda", 8);
  cfg.sclPin    = prefs.getInt("scl", 7);
  cfg.imuAddr   = (uint8_t)prefs.getUChar("iaddr", 0x69);
  cfg.off0Us    = prefs.getInt("off0", 0);
  cfg.off1Us    = prefs.getInt("off1", 0);
  cfg.sign0     = prefs.getInt("sign0", -1);
  cfg.sign1     = prefs.getInt("sign1", -1);
  cfg.spanUs    = prefs.getInt("span", 1000);
  cfg.imuYawDeg = prefs.getInt("iyaw", 90);
  cfg.autoGetup = prefs.getBool("auto", false);
  prefs.end();
}

void saveConfig() {
  prefs.begin("selfrising", false);
  prefs.putInt("sda", cfg.sdaPin);
  prefs.putInt("scl", cfg.sclPin);
  prefs.putUChar("iaddr", cfg.imuAddr);
  prefs.putInt("off0", cfg.off0Us);
  prefs.putInt("off1", cfg.off1Us);
  prefs.putInt("sign0", cfg.sign0);
  prefs.putInt("sign1", cfg.sign1);
  prefs.putInt("span", cfg.spanUs);
  prefs.putInt("iyaw", cfg.imuYawDeg);
  prefs.putBool("auto", cfg.autoGetup);
  prefs.end();
  Serial.println("[OK] Config saved to NVS.");
}

// ================= Get-Up Policy State Machine =================
const char* modeName(RobotMode m) {
  switch (m) {
    case MODE_GETUP: return "GETUP";
    case MODE_GETUP_DONE: return "DONE";
    case MODE_GETUP_ABORT: return "ABORT";
    default: return "IDLE";
  }
}

void startGetup() {
  if (!imuReady) {
    Serial.println("[ERR] BMI160 not ready!");
    return;
  }
  servo0TargetRad = 0.0f;
  servo1TargetRad = 0.0f;
  robotMode = MODE_GETUP;
  getupStartMs = millis();
  uprightStartMs = 0;
  lastPolicyUs = 0;
  writeServoTargetsRad(0.0f, 0.0f);
  Serial.println("[STATE] GETUP started");
}

void stopGetup(RobotMode nextMode) {
  robotMode = nextMode;
  lastGetupEndMs = millis();
  fallStartMs = 0;
  servo0TargetRad = 0.0f;
  servo1TargetRad = 0.0f;
  manual0Deg = 0.0f;
  manual1Deg = 0.0f;
  writeServoTargetsRad(0.0f, 0.0f);
  Serial.printf("[STATE] Stopped -> %s\n", modeName(nextMode));
}

void updateAutoGetup() {
  if (!cfg.autoGetup || !imuReady || robotMode == MODE_GETUP) {
    fallStartMs = 0;
    return;
  }
  uint32_t nowMs = millis();
  if (nowMs - lastGetupEndMs < AUTO_RESTART_COOLDOWN_MS) {
    fallStartMs = 0;
    return;
  }
  bool fallen = (fabsf(bodyRoll) > AUTO_FALL_TILT_RAD) || (fabsf(bodyPitch) > AUTO_FALL_TILT_RAD);
  if (!fallen) {
    fallStartMs = 0;
    if (robotMode == MODE_GETUP_DONE || robotMode == MODE_GETUP_ABORT) {
      robotMode = MODE_IDLE;
    }
    return;
  }
  if (fallStartMs == 0) fallStartMs = nowMs;
  if (nowMs - fallStartMs > AUTO_FALL_HOLD_MS) {
    startGetup();
  }
}

void runGetupPolicy() {
  uint32_t nowUs = micros();
  if (lastPolicyUs != 0 && (nowUs - lastPolicyUs) < GETUP_PERIOD_US) return;
  lastPolicyUs = nowUs;

  // Match training basins near +-90 deg pitch where Euler roll wraps between 0 and +-pi
  float policyRoll = bodyRoll;
  if (bodyPitch < -1.20f && fabsf(policyRoll) < 1.20f) {
    policyRoll = (policyRoll >= 0.0f) ? 3.05f : -3.05f;
  } else if (bodyPitch > 1.20f && policyRoll < -1.20f) {
    policyRoll = 0.0f;
  }

  float obs[OBS_DIM] = {
    policyRoll,
    bodyPitch,
    servo0TargetRad,
    servo1TargetRad,
  };
  float action[ACTION_DIM] = {0.0f, 0.0f};
  forward_policy(obs, action);

  action[0] = clampf(action[0], -1.0f, 1.0f);
  action[1] = clampf(action[1], -1.0f, 1.0f);

  servo0TargetRad = clampf(servo0TargetRad + action[0] * TARGET_DELTA_RAD, -TARGET_LIMIT_RAD, TARGET_LIMIT_RAD);
  servo1TargetRad = clampf(servo1TargetRad + action[1] * TARGET_DELTA_RAD, -TARGET_LIMIT_RAD, TARGET_LIMIT_RAD);
  writeServoTargetsRad(servo0TargetRad, servo1TargetRad);

  uint32_t nowMs = millis();
  bool upright = (fabsf(bodyRoll) < GETUP_DONE_TILT_RAD) && (fabsf(bodyPitch) < GETUP_DONE_TILT_RAD);
  if (upright) {
    if (uprightStartMs == 0) uprightStartMs = nowMs;
    if (nowMs - uprightStartMs > GETUP_DONE_HOLD_MS) {
      stopGetup(MODE_GETUP_DONE);
      return;
    }
  } else {
    uprightStartMs = 0;
  }

  if (nowMs - getupStartMs > GETUP_TIMEOUT_MS) {
    stopGetup(MODE_GETUP_ABORT);
  }
}

// ================= Serial CLI =================
void printStatus() {
  float bx, by, bz;
  imuToBody(rawAx, rawAy, rawAz, bx, by, bz);
  Serial.println("========== SelfRising ESP32-S3 Local Firmware ==========");
  Serial.printf("Mode      : %s | autoGetup=%s\n", modeName(robotMode), cfg.autoGetup ? "ON" : "OFF");
  Serial.printf("BMI160    : %s | SDA=GPIO%d SCL=GPIO%d addr=0x%02X yaw=%d deg\n",
                imuReady ? "READY" : "NOT FOUND", cfg.sdaPin, cfg.sclPin, cfg.imuAddr, cfg.imuYawDeg);
  Serial.printf("Body Acc  : ax=%.3f ay=%.3f az=%.3f (raw: %.2f,%.2f,%.2f)\n",
                bx, by, bz, rawAx, rawAy, rawAz);
  Serial.printf("Body Tilt : roll=%.3f rad (%.1f deg) | pitch=%.3f rad (%.1f deg)\n",
                bodyRoll, bodyRoll * RAD_TO_DEG, bodyPitch, bodyPitch * RAD_TO_DEG);
  Serial.printf("Servo A0  : GPIO%d | sign=%+d off=%d us | target=%.1f deg\n",
                SERVO0_PIN, cfg.sign0, cfg.off0Us, manual0Deg);
  Serial.printf("Servo A1  : GPIO%d | sign=%+d off=%d us | target=%.1f deg\n",
                SERVO1_PIN, cfg.sign1, cfg.off1Us, manual1Deg);
  Serial.printf("PWM Span  : +/-%d us for +/-90 deg\n", cfg.spanUs);
  Serial.println("========================================================");
}

void printHelp() {
  Serial.println("Commands: status | imu | calgyro | yaw <0|90|180|270> | zero | s0 <deg> | s1 <deg>");
  Serial.println("          off0 <us> | off1 <us> | inv0 | inv1 | span <us> | getup | stop | auto on/off | save");
}

void handleCommand(String line) {
  line.trim();
  if (line.length() == 0) return;
  if (line == "help" || line == "?") {
    printHelp();
  } else if (line == "status") {
    printStatus();
  } else if (line == "imu") {
    streamImu = !streamImu;
    Serial.printf("[OK] IMU stream %s\n", streamImu ? "ON" : "OFF");
  } else if (line == "calgyro") {
    calibrateGyroBias();
    Serial.printf("[OK] Gyro bias: %.2f, %.2f, %.2f dps\n", gyroBiasX, gyroBiasY, gyroBiasZ);
  } else if (line.startsWith("yaw ")) {
    int y = line.substring(4).toInt();
    if (y == 0 || y == 90 || y == 180 || y == 270) {
      cfg.imuYawDeg = y;
      initQuatFromAccel();
      Serial.printf("[OK] imuYawDeg = %d\n", cfg.imuYawDeg);
    } else {
      Serial.println("[ERR] Usage: yaw <0|90|180|270>");
    }
  } else if (line == "zero") {
    robotMode = MODE_IDLE;
    manual0Deg = 0.0f; manual1Deg = 0.0f;
    writeServoTargetsRad(0.0f, 0.0f);
    Serial.println("[OK] Servos centered (0, 0 deg)");
  } else if (line.startsWith("s0 ")) {
    robotMode = MODE_IDLE;
    manual0Deg = clampf(line.substring(3).toFloat(), -90.0f, 90.0f);
    writeServoTargetsRad(manual0Deg * DEG_TO_RAD, manual1Deg * DEG_TO_RAD);
    Serial.printf("[OK] A0 -> %.1f deg\n", manual0Deg);
  } else if (line.startsWith("s1 ")) {
    robotMode = MODE_IDLE;
    manual1Deg = clampf(line.substring(3).toFloat(), -90.0f, 90.0f);
    writeServoTargetsRad(manual0Deg * DEG_TO_RAD, manual1Deg * DEG_TO_RAD);
    Serial.printf("[OK] A1 -> %.1f deg\n", manual1Deg);
  } else if (line.startsWith("off0 ")) {
    cfg.off0Us = (int)clampf((float)line.substring(5).toInt(), -300.0f, 300.0f);
    writeServoTargetsRad(manual0Deg * DEG_TO_RAD, manual1Deg * DEG_TO_RAD);
    Serial.printf("[OK] off0 = %d us\n", cfg.off0Us);
  } else if (line.startsWith("off1 ")) {
    cfg.off1Us = (int)clampf((float)line.substring(5).toInt(), -300.0f, 300.0f);
    writeServoTargetsRad(manual0Deg * DEG_TO_RAD, manual1Deg * DEG_TO_RAD);
    Serial.printf("[OK] off1 = %d us\n", cfg.off1Us);
  } else if (line == "inv0") {
    cfg.sign0 = -cfg.sign0;
    writeServoTargetsRad(manual0Deg * DEG_TO_RAD, manual1Deg * DEG_TO_RAD);
    Serial.printf("[OK] sign0 = %+d\n", cfg.sign0);
  } else if (line == "inv1") {
    cfg.sign1 = -cfg.sign1;
    writeServoTargetsRad(manual0Deg * DEG_TO_RAD, manual1Deg * DEG_TO_RAD);
    Serial.printf("[OK] sign1 = %+d\n", cfg.sign1);
  } else if (line.startsWith("span ")) {
    cfg.spanUs = (int)clampf((float)line.substring(5).toInt(), 300.0f, 1100.0f);
    writeServoTargetsRad(manual0Deg * DEG_TO_RAD, manual1Deg * DEG_TO_RAD);
    Serial.printf("[OK] span = +/-%d us\n", cfg.spanUs);
  } else if (line == "getup") {
    startGetup();
  } else if (line == "stop") {
    cfg.autoGetup = false;
    stopGetup(MODE_IDLE);
  } else if (line == "auto on") {
    cfg.autoGetup = true;
    Serial.println("[OK] autoGetup = ON (run 'save' to persist)");
  } else if (line == "auto off") {
    cfg.autoGetup = false;
    stopGetup(MODE_IDLE);
    Serial.println("[OK] autoGetup = OFF");
  } else if (line == "save") {
    saveConfig();
  } else {
    Serial.printf("[ERR] Unknown command: %s\n", line.c_str());
  }
}

void pollSerial() {
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\r' || c == '\n') {
      if (cmdBuf.length() > 0) {
        handleCommand(cmdBuf);
        cmdBuf = "";
      }
    } else if (cmdBuf.length() < 96) {
      cmdBuf += c;
    }
  }
}

void setup() {
  Serial.begin(115200);
#if ARDUINO_USB_MODE == 1 && ARDUINO_USB_CDC_ON_BOOT == 1
  Serial.setTxTimeoutMs(0);
#endif
  delay(200);
  loadConfig();
  servoInit();
  writeServoTargetsRad(0.0f, 0.0f);

  if (initBmi160()) {
    calibrateGyroBias();
    Serial.printf("[READY] BMI160 OK (SDA=%d SCL=%d 0x%02X yaw=%d) auto=%s\n",
                  cfg.sdaPin, cfg.sclPin, cfg.imuAddr, cfg.imuYawDeg, cfg.autoGetup ? "ON" : "OFF");
  } else {
    Serial.println("[ERR] BMI160 NOT found!");
  }
}

void loop() {
  pollSerial();
  updateImu();
  updateAutoGetup();

  if (robotMode == MODE_GETUP) {
    runGetupPolicy();
    delay(1);
  } else {
    delay(2);
  }

  if (streamImu && (millis() - lastStreamMs >= 100)) {
    lastStreamMs = millis();
    Serial.printf("mode=%s roll=%.3frad(%.1fdeg) pitch=%.3frad(%.1fdeg) t=(%.2f,%.2f)\n",
                  modeName(robotMode),
                  bodyRoll, bodyRoll * RAD_TO_DEG,
                  bodyPitch, bodyPitch * RAD_TO_DEG,
                  servo0TargetRad, servo1TargetRad);
  }
}
