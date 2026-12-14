# Integration checks: real Jekyll reads, generation, output, and stale-file cleanup.
require "jekyll"
require "bundler"
Bundler.require(:jekyll_plugins) # Match the CLI, including GitHub Pages safe-mode hooks.
require "tmpdir"
require "fileutils"

Dir.mktmpdir("bair-visibility-") do |root|
  source = File.join(root, "source")
  dest = File.join(root, "output")
  FileUtils.mkdir_p(File.join(source, "_posts"))
  FileUtils.mkdir_p(File.join(source, "_drafts"))
  cases = {
    "released" => "",
    "flagged" => "published: false\n",
    "tagged" => "tags: [unpublished]\npublished: true\n",
    "labelled" => "draft_label: unpublished\npublished: true\n",
    "future" => "date: 2099-12-31\n"
  }
  cases.each do |name, metadata|
    File.write(File.join(source, "_posts", "2020-01-01-#{name}.md"),
               "---\ntitle: #{name}\npermalink: /#{name}/\n#{metadata}---\n#{name}")
  end
  File.write(File.join(source, "_drafts", "draft.md"),
             "---\ntitle: draft\npermalink: /draft/\n---\ndraft")
  %w(index.html archive.html feed.xml sitemap.xml).each do |file|
    File.write(File.join(source, file), "---\n---\n{% for post in site.posts %}{{ post.url }}\n{% endfor %}")
  end
  build = lambda do |env, override = nil|
    ENV["JEKYLL_ENV"] = env
    config = Jekyll.configuration({
      "source" => source, "destination" => dest, "quiet" => true, "theme" => nil,
      "plugins_dir" => File.expand_path("../_plugins", __dir__),
      "unpublished" => true, "show_drafts" => true, "future" => true,
      "deployment_environment" => override
    })
    Jekyll::Site.new(config).process
  end
  verify = lambda do |names|
    (cases.keys + ["draft"]).each do |name|
      expected = names.include?(name)
      raise "Wrong output for #{name}" unless File.exist?(File.join(dest, name, "index.html")) == expected
      %w(index.html archive.html feed.xml sitemap.xml).each do |file|
        found = File.read(File.join(dest, file)).include?("/#{name}/")
        raise "Wrong listing in #{file} for #{name}" unless found == expected
      end
    end
  end
  build.call("staging")
  verify.call(cases.keys + ["draft"])
  build.call("production") # Reuse destination: also checks removal of stale preview pages.
  verify.call(["released"])
  build.call("staging")
  verify.call(cases.keys + ["draft"])
  build.call("development", "production")
  verify.call(["released"])
  puts "PASS: staging includes candidates; production excludes flags, tags, labels, drafts and future posts; stale output removed."
end
