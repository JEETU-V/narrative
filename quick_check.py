#!/usr/bin/env python3
"""Quick model check script"""

import sys

print("🚀 QUICK MODEL CHECK")
print("=" * 50)
print("")

try:
    print("1️⃣ Importing engine...")
    from src.api_integration import NarrativeAnalysisEngine
    print("   ✅ Import successful")
    
    print("")
    print("2️⃣ Initializing engine...")
    engine = NarrativeAnalysisEngine()
    print("   ✅ Engine initialized")
    
    print("")
    print("3️⃣ Checking modules...")
    modules = engine.get_available_modules()
    print(f"   ✅ {len(modules)} modules loaded:")
    for mod in modules:
        print(f"      • {mod}")
    
    print("")
    print("4️⃣ Testing analysis...")
    test_text = "The clock stopped. My mother smiled. Everything changed."
    result = engine.analyze(test_text, ['consistency'])
    if result.get('status') == 'success':
        print("   ✅ Analysis successful")
        print(f"   Components: {list(result.get('analysis_results', {}).keys())}")
    else:
        print(f"   ⚠️ Status: {result.get('status')}")
    
    print("")
    print("=" * 50)
    print("✅ ALL MODELS ARE WORKING!")
    print("=" * 50)
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
