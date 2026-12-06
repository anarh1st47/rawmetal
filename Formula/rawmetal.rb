class Rawmetal < Formula
  desc "Native C++/Metal LLM inference engine for Apple Silicon (GGUF, MLX, ANE, SSD MoE streaming)"
  homepage "https://github.com/anarh1st47/rawmetal"
  license "Apache-2.0"

  # Option 1 (recommended): prebuilt relocatable macOS arm64 release archive built by scripts/package_release.sh
  # Update version and sha256 after publishing a GitHub Release:
  url "https://github.com/anarh1st47/rawmetal/releases/download/v0.9.0-beta/rawmetal-v0.9.0-beta-macos-arm64.tar.gz"
  version "0.9.0-beta"
  sha256 "2a802c893d1b6dae2bf354dc218069135582661d1ee3feb8fea30e3124b4a4e1"

  # Option 2: build latest main from source (`brew install --HEAD`)
  head "https://github.com/anarh1st47/rawmetal.git", branch: "main"

  depends_on :macos
  depends_on arch: :arm64

  head do
    depends_on "cmake" => :build
  end

  def install
    if File.exist?("bin/rawmetal")
      # Prebuilt relocatable archive layout (bin/rawmetal + share/rawmetal/shaders/)
      bin.install "bin/rawmetal"
      (share/"rawmetal/shaders").install Dir["share/rawmetal/shaders/*"]
    else
      # Source build (--HEAD)
      system "cmake", "-S", ".", "-B", "build",
             "-DCMAKE_BUILD_TYPE=Release",
             "-DBUILD_TESTING=OFF",
             *std_cmake_args
      system "cmake", "--build", "build", "-j"
      system "cmake", "--install", "build"
    end
    prefix.install "LICENSE", "NOTICE"
  end

  test do
    assert_match "rawmetal", shell_output("#{bin}/rawmetal --version")
    assert_match "rawmetal", shell_output("#{bin}/rawmetal --help 2>&1")
    assert_predicate share/"rawmetal/shaders/gemma4.metal", :exist?
    assert_predicate share/"rawmetal/shaders/gemma4_vision.metal", :exist?
    assert_predicate share/"rawmetal/shaders/blocks.metal", :exist?
    assert_predicate share/"rawmetal/shaders/flashnext.metal", :exist?
  end
end
