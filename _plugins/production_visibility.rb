# Exclude unreleased content before pagination, feeds, and sitemaps are generated.
module BairProductionVisibility
  def self.production?(site)
    Jekyll.env == "production" || site.config["deployment_environment"] == "production"
  end

  def self.unpublished?(document)
    data = document.data
    tags = Array(data["tags"]).flat_map { |tag| tag.to_s.downcase.split }
    data["published"].to_s.downcase == "false" ||
      tags.include?("unpublished") ||
      data["draft_label"].to_s.strip.downcase == "unpublished"
  end
end

Jekyll::Hooks.register :site, :after_reset do |site|
  next unless BairProductionVisibility.production?(site)

  # Reproduce the release clock for feeds and cache keys without admitting future posts.
  if ENV.key?("SOURCE_DATE_EPOCH")
    release_time = Time.at(Integer(ENV.fetch("SOURCE_DATE_EPOCH")))
    site.time = [site.time, release_time].min
  end

  # Environment wins over accidental --unpublished, --drafts and --future flags.
  %w(unpublished show_drafts future).each do |option|
    site.config[option] = false
    site.public_send("#{option}=", false)
  end
  site.config["incremental"] = false
end

Jekyll::Hooks.register :site, :post_read do |site|
  next unless BairProductionVisibility.production?(site)

  site.collections.each_value do |collection|
    collection.docs.reject! { |doc| BairProductionVisibility.unpublished?(doc) }
  end
  site.pages.reject! { |page| BairProductionVisibility.unpublished?(page) }
end
