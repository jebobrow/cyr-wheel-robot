#include <Adafruit_NeoPixel.h>

// PIN 12 is connected to the onboard NeoPixel
#define PIN_NEO_PIXEL  12  // Data Pin
#define NEOPIXEL_POWER 11  // Power Enable Pin
#define NUM_PIXELS      1   // Built-in NeoPixel is a single LED

Adafruit_NeoPixel pixel(NUM_PIXELS, PIN_NEO_PIXEL, NEO_GRB + NEO_KHZ800);

void setup() {
  Serial.begin(115200);
  pinMode(NEOPIXEL_POWER, OUTPUT);
  digitalWrite(NEOPIXEL_POWER, HIGH);
  pixel.begin();
  pixel.setBrightness(100);
  pixel.show();           // clear/reset
}

void loop() {
  pixel.setPixelColor(0, pixel.Color(255, 0, 0)); // Red
  pixel.show();
  Serial.println("Red");
  delay(1000);
  
  pixel.setPixelColor(0, pixel.Color(0, 255, 0)); // Green
  pixel.show();
  Serial.println("Green");
  delay(1000);
  
  pixel.setPixelColor(0, pixel.Color(0, 0, 255)); // Blue
  pixel.show();
  Serial.println("Blue");
  delay(1000);
}
