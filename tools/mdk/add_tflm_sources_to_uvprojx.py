#!/usr/bin/env python3
"""Add a generated TFLM source tree to an MDK/uVision project.

The script updates the XML groups inside a .uvprojx file. It is intended for
source trees produced by tensorflow/lite/micro/tools/project_generation/
create_tflm_tree.py.
"""

import argparse
import fnmatch
import os
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET


SOURCE_FILE_TYPES = {
    ".c": "1",
    ".cc": "8",
    ".cpp": "8",
    ".cxx": "8",
    ".s": "2",
    ".asm": "2",
}

HEADER_FILE_TYPES = {
    ".h": "5",
    ".hh": "5",
    ".hpp": "5",
    ".hxx": "5",
    ".inc": "5",
}

DEFAULT_INCLUDE_DIRS = (
    ".",
    "third_party/flatbuffers/include",
    "third_party/gemmlowp",
    "third_party/kissfft",
    "third_party/ruy",
    "third_party/cmsis",
    "third_party/cmsis/CMSIS/Core/Include",
    "third_party/cmsis_nn",
    "third_party/cmsis_nn/Include",
)

DEFAULT_DEFINES = (
    "TF_LITE_STATIC_MEMORY",
    "TF_LITE_MCU_DEBUG_LOG",
    "PROJECT_GENERATION",
    "CMSIS_NN",
    "KERNELS_OPTIMIZED_FOR_SPEED",
    "ARM_MATH_DSP",
)

EXCLUDED_DIR_NAMES = {
    ".git",
    ".github",
    "benchmark",
    "benchmarks",
    "doc",
    "docs",
    "documentation",
    "test",
    "testing",
    "tests",
    "testdata",
    "test_data",
}

EXCLUDED_FILE_PATTERNS = (
    "*_test.c",
    "*_test.cc",
    "*_test.cpp",
    "*_test.cxx",
    "*test_data*.c",
    "*test_data*.cc",
    "*test_data*.cpp",
    "*testdata*.c",
    "*testdata*.cc",
    "*testdata*.cpp",
)


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Add generated TFLM source files to an MDK .uvprojx group."
    )
    parser.add_argument(
        "--project", required=True, help="Path to the MDK/uVision .uvprojx file."
    )
    parser.add_argument(
        "--tree",
        required=True,
        help="Path to the generated TFLM tree, for example gen/tflm_src_tree.",
    )
    parser.add_argument(
        "--group", default="TFLM", help="MDK group name to create or replace."
    )
    parser.add_argument(
        "--target",
        help="Only update the MDK target with this TargetName. Defaults to all targets.",
    )
    parser.add_argument(
        "--with-headers",
        action="store_true",
        help="Also add header files to the MDK group for source browsing.",
    )
    parser.add_argument(
        "--include-examples",
        action="store_true",
        help="Include all files under tensorflow/lite/micro/examples.",
    )
    parser.add_argument(
        "--example",
        action="append",
        default=[],
        help="Include one example by name, for example --example person_detection.",
    )
    parser.add_argument(
        "--include-tests",
        action="store_true",
        help="Do not filter directories and files that look like tests.",
    )
    parser.add_argument(
        "--no-include-paths",
        action="store_true",
        help="Do not update MDK C/C++ IncludePath entries.",
    )
    parser.add_argument(
        "--extra-include",
        action="append",
        default=[],
        help="Add an extra include directory. Repeat for multiple directories.",
    )
    parser.add_argument(
        "--no-defines",
        action="store_true",
        help="Do not update MDK C/C++ preprocessor Define entries.",
    )
    parser.add_argument(
        "--extra-define",
        action="append",
        default=[],
        help="Add an extra preprocessor define. Repeat for multiple defines.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print what would change only."
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Do not create a .uvprojx.bak backup before writing.",
    )
    return parser.parse_args()


def _mdk_path(project_dir, path):
    try:
        relative_path = os.path.relpath(path, project_dir)
    except ValueError:
        relative_path = str(path)
    return relative_path.replace("/", "\\")


def _normalized_parts(path):
    return tuple(part.lower() for part in path.parts)


def _is_under_examples(relative_path):
    parts = _normalized_parts(relative_path)
    marker = ("tensorflow", "lite", "micro", "examples")
    for index in range(0, len(parts) - len(marker) + 1):
        if parts[index : index + len(marker)] == marker:
            return True
    return False


def _example_name(relative_path):
    parts = _normalized_parts(relative_path)
    marker = ("tensorflow", "lite", "micro", "examples")
    for index in range(0, len(parts) - len(marker)):
        if parts[index : index + len(marker)] == marker:
            return parts[index + len(marker)]
    return None


def _is_filtered_test_path(relative_path):
    parts = _normalized_parts(relative_path)
    if any(part in EXCLUDED_DIR_NAMES for part in parts[:-1]):
        return True

    file_name = relative_path.name.lower()
    return any(fnmatch.fnmatch(file_name, pattern) for pattern in EXCLUDED_FILE_PATTERNS)


def _file_type(path, include_headers):
    extension = path.suffix.lower()
    if extension in SOURCE_FILE_TYPES:
        return SOURCE_FILE_TYPES[extension]
    if include_headers and extension in HEADER_FILE_TYPES:
        return HEADER_FILE_TYPES[extension]
    return None


def _collect_files(tree_dir, args):
    requested_examples = {example.lower() for example in args.example}
    files = []

    for path in sorted(tree_dir.rglob("*"), key=lambda item: str(item).lower()):
        if not path.is_file():
            continue

        relative_path = path.relative_to(tree_dir)
        file_type = _file_type(path, args.with_headers)
        if file_type is None:
            continue

        if not args.include_tests and _is_filtered_test_path(relative_path):
            continue

        if _is_under_examples(relative_path):
            example_name = _example_name(relative_path)
            if requested_examples:
                if example_name not in requested_examples:
                    continue
            elif not args.include_examples:
                continue

        files.append((path, file_type))

    return files


def _indent(element, level=0):
    indent_text = "\n" + level * "  "
    child_indent_text = "\n" + (level + 1) * "  "

    if len(element):
        if not element.text or not element.text.strip():
            element.text = child_indent_text
        for child in element:
            _indent(child, level + 1)
        if not child.tail or not child.tail.strip():
            child.tail = indent_text
    if level and (not element.tail or not element.tail.strip()):
        element.tail = indent_text


def _child_text(element, name):
    child = element.find(name)
    if child is None or child.text is None:
        return ""
    return child.text.strip()


def _find_target_groups(root, target_name):
    target_nodes = root.findall(".//Target")
    if target_nodes:
        selected = []
        for target_node in target_nodes:
            current_name = _child_text(target_node, "TargetName")
            if target_name and current_name != target_name:
                continue
            groups_node = target_node.find("Groups")
            if groups_node is not None:
                selected.append((current_name, groups_node))
        return selected

    groups_node = root.find(".//Groups")
    if groups_node is None or target_name:
        return []
    return [("", groups_node)]


def _find_targets(root, target_name):
    target_nodes = root.findall(".//Target")
    if not target_nodes:
        return []

    selected = []
    for target_node in target_nodes:
        current_name = _child_text(target_node, "TargetName")
        if target_name and current_name != target_name:
            continue
        selected.append((current_name, target_node))
    return selected


def _remove_existing_group(groups_node, group_name):
    removed = 0
    for group_node in list(groups_node.findall("Group")):
        if _child_text(group_node, "GroupName") == group_name:
            groups_node.remove(group_node)
            removed += 1
    return removed


def _mdk_file_path(project_dir, source_file):
    return _mdk_path(project_dir, source_file)


def _include_key(path_text):
    return os.path.normcase(path_text.replace("/", "\\").rstrip("\\"))


def _define_key(define_text):
    return define_text.strip()


def _get_or_create_child(parent, name):
    child = parent.find(name)
    if child is None:
        child = ET.SubElement(parent, name)
    return child


def _include_paths(tree_dir, project_dir, extra_includes):
    paths = []
    for include_dir in DEFAULT_INCLUDE_DIRS:
        paths.append(_mdk_path(project_dir, tree_dir / include_dir))
    for include_dir in extra_includes:
        paths.append(_mdk_path(project_dir, Path(include_dir).resolve()))
    return paths


def _split_defines(define_text):
    if not define_text:
        return []
    normalized = define_text.replace(";", ",")
    return [item.strip() for item in normalized.split(",") if item.strip()]


def _join_defines(existing_text, defines):
    if existing_text and ";" in existing_text and "," not in existing_text:
        return ";".join(defines)
    return ", ".join(defines)


def _update_include_paths(target_node, include_paths):
    target_option = _get_or_create_child(target_node, "TargetOption")
    target_arm_ads = _get_or_create_child(target_option, "TargetArmAds")
    cads = _get_or_create_child(target_arm_ads, "Cads")
    various_controls = _get_or_create_child(cads, "VariousControls")
    include_path_node = _get_or_create_child(various_controls, "IncludePath")

    existing_paths = []
    if include_path_node.text:
        existing_paths = [
            item.strip() for item in include_path_node.text.split(";") if item.strip()
        ]

    seen = {_include_key(path) for path in existing_paths}
    added = []
    for include_path in include_paths:
        key = _include_key(include_path)
        if key in seen:
            continue
        existing_paths.append(include_path)
        seen.add(key)
        added.append(include_path)

    include_path_node.text = ";".join(existing_paths)
    return added


def _update_defines(target_node, defines):
    target_option = _get_or_create_child(target_node, "TargetOption")
    target_arm_ads = _get_or_create_child(target_option, "TargetArmAds")
    cads = _get_or_create_child(target_arm_ads, "Cads")
    various_controls = _get_or_create_child(cads, "VariousControls")
    define_node = _get_or_create_child(various_controls, "Define")

    existing_text = define_node.text or ""
    existing_defines = _split_defines(existing_text)
    seen = {_define_key(item) for item in existing_defines}
    added = []

    for define in defines:
        define = define.strip()
        if not define:
            continue
        key = _define_key(define)
        if key in seen:
            continue
        existing_defines.append(define)
        seen.add(key)
        added.append(define)

    define_node.text = _join_defines(existing_text, existing_defines)
    return added


def _make_group(group_name, project_dir, files):
    group_node = ET.Element("Group")
    ET.SubElement(group_node, "GroupName").text = group_name
    files_node = ET.SubElement(group_node, "Files")

    for source_file, file_type in files:
        file_node = ET.SubElement(files_node, "File")
        ET.SubElement(file_node, "FileName").text = source_file.name
        ET.SubElement(file_node, "FileType").text = file_type
        ET.SubElement(file_node, "FilePath").text = _mdk_file_path(project_dir, source_file)

    return group_node


def main():
    args = _parse_args()
    project_path = Path(args.project).resolve()
    tree_dir = Path(args.tree).resolve()

    if not project_path.is_file():
        raise FileNotFoundError("Project file not found: %s" % project_path)
    if project_path.suffix.lower() != ".uvprojx":
        raise ValueError("Project must be a .uvprojx file: %s" % project_path)
    if not tree_dir.is_dir():
        raise FileNotFoundError("Generated TFLM tree not found: %s" % tree_dir)

    files = _collect_files(tree_dir, args)
    if not files:
        raise RuntimeError("No source files matched the selected filters.")

    xml_tree = ET.parse(project_path)
    root = xml_tree.getroot()
    target_groups = _find_target_groups(root, args.target)
    if not target_groups:
        if args.target:
            raise RuntimeError("No target named %s found in %s" % (args.target, project_path))
        raise RuntimeError("No <Groups> node found in %s" % project_path)

    removed_count = 0
    for _, groups_node in target_groups:
        removed_count += _remove_existing_group(groups_node, args.group)
        groups_node.append(_make_group(args.group, project_path.parent, files))

    added_include_paths = {}
    added_defines = {}
    target_nodes = []
    if not args.no_include_paths or not args.no_defines:
        target_nodes = _find_targets(root, args.target)
        if not target_nodes:
            raise RuntimeError("No <Target> node found for updating options.")

    if not args.no_include_paths:
        include_paths = _include_paths(tree_dir, project_path.parent, args.extra_include)
        for target_name, target_node in target_nodes:
            added_include_paths[target_name or "<project>"] = _update_include_paths(
                target_node, include_paths
            )

    if not args.no_defines:
        defines = list(DEFAULT_DEFINES) + args.extra_define
        for target_name, target_node in target_nodes:
            added_defines[target_name or "<project>"] = _update_defines(
                target_node, defines
            )

    source_count = sum(1 for _, file_type in files if file_type != "5")
    header_count = sum(1 for _, file_type in files if file_type == "5")
    target_names = [target_name or "<project>" for target_name, _ in target_groups]

    print("Project: %s" % project_path)
    print("TFLM tree: %s" % tree_dir)
    print("Group: %s" % args.group)
    print("Targets: %s" % ", ".join(target_names))
    print("Files: %d source, %d header" % (source_count, header_count))
    print("Removed existing groups: %d" % removed_count)
    if args.no_include_paths:
        print("Include paths: skipped")
    else:
        added_count = sum(len(paths) for paths in added_include_paths.values())
        print("Include paths added: %d" % added_count)
        for target_name, paths in added_include_paths.items():
            if paths:
                print("  %s:" % target_name)
                for path in paths:
                    print("    %s" % path)
    if args.no_defines:
        print("Defines: skipped")
    else:
        added_count = sum(len(defines) for defines in added_defines.values())
        print("Defines added: %d" % added_count)
        for target_name, defines in added_defines.items():
            if defines:
                print("  %s:" % target_name)
                for define in defines:
                    print("    %s" % define)

    if args.dry_run:
        print("Dry run only; project file was not modified.")
        return 0

    if not args.no_backup:
        backup_path = project_path.with_name(project_path.name + ".bak")
        shutil.copy2(project_path, backup_path)
        print("Backup: %s" % backup_path)

    _indent(root)
    xml_tree.write(project_path, encoding="UTF-8", xml_declaration=True)
    print("Updated: %s" % project_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
