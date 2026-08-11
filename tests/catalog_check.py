"""Print the tool catalog with risk and confirmation policy."""

from jarvis.tools.catalog import build_registry

registry = build_registry()
rows = registry.list_tools()

print(f"{len(rows)} tools registered across {len(registry.categories)} categories\n")
print(f"  {'RISK':<9} {'CONFIRM':<8} {'CATEGORY':<9} NAME")
print("  " + "-" * 58)
for row in rows:
    print(
        f"  {row['risk']:<9} {str(row['confirms']):<8} "
        f"{row['category']:<9} {row['name']}"
    )

confirmed = [r["name"] for r in rows if r["confirms"]]
print(f"\nRequire confirmation ({len(confirmed)}): {', '.join(confirmed)}")
