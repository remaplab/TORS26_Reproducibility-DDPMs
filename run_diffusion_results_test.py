import os

if "__main__" == __name__:
    for subdir, dirs, files in os.walk("result_experiments"):
        for file in files:
            if file.endswith("_SearchBayesianSkopt.txt"):
                file_text = open(os.path.join(subdir, file), 'r').read()
                if "Config 49" not in file_text and "exceeding the maximum threshold of 14.00 day" not in file_text:
                    print("Error: {} seems incomplete. Probably the search have failed.".format(os.path.join(subdir, file)))


def rename_with_seed(seed, output_file_name_root, output_folder_path):
    output_file_list = [filename for filename in os.listdir(output_folder_path)
                        if (filename.startswith(output_file_name_root))]
    for file in output_file_list:
        file_suffix = remove_prefix(file, output_file_name_root)
        os.rename(os.path.join(output_folder_path, file), os.path.join(output_folder_path, output_file_name_root) + "_seed{}".format(seed) + file_suffix)


def remove_prefix(input_string: str, prefix: str):
    if prefix and input_string.startswith(prefix):
        return input_string[len(prefix):]
    return input_string