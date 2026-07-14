import importlib
import pkgutil

# Dynamically import all sibling modules in this package to trigger registrations
for _, module_name, _ in pkgutil.walk_packages(__path__):
    importlib.import_module(f"{__name__}.{module_name}")
